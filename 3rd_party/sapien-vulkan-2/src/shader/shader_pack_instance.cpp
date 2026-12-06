#include "svulkan2/shader/shader_pack_instance.h"
#include "../common/logger.h"
#include "svulkan2/common/launch_policy.h"
#include "svulkan2/core/context.h"
#include "svulkan2/resource/manager.h"
#include "svulkan2/shader/deferred.h"
#include "svulkan2/shader/gbuffer.h"
#include "svulkan2/shader/primitive.h"
#include "svulkan2/shader/primitive_shadow.h"
#include "svulkan2/shader/shadow.h"
#include <set>
#include <utility>

namespace svulkan2 {
namespace shader {

ShaderPackInstance::ShaderPackInstance(std::shared_ptr<core::Context> context,
                                       ShaderPackInstanceDesc const &desc)
    : mDesc(desc), mContext(std::move(context)) {
  if (!mContext) {
    throw std::runtime_error("failed to create shader pack instance: context must not be null");
  }
  // compile GLSL immediately
  mShaderPack = resource::SVResourceManager::Get()->CreateShaderPack(mDesc.config->shaderDir,
                                                                  mDesc.config->shaderDefines);
}

static vk::UniqueDescriptorSetLayout
createGPUSceneDescriptorSetLayout(vk::Device device, uint32_t maxNumTextures,
                                   DescriptorSetDescription const &desc) {
  // common/scene.glsl: 0 transforms[], 1 the draw's instance, 2 materials[], 3 textures[],
  // 4 the optional customObjectData[], 5 the draw's material. Storage buffers are bound whole;
  // the two uniform buffers are bound at the draw's dynamic offsets. textures[] has a fixed
  // descriptor count and is not partially bound, so every slot holds a valid descriptor (slot 0
  // and the unused slots the default texture); the renderer writes it before recording.
  auto stages = vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment;
  std::vector<vk::DescriptorSetLayoutBinding> bindings{
      {0, vk::DescriptorType::eStorageBuffer, 1, stages},
      {1, vk::DescriptorType::eUniformBufferDynamic, 1, stages},
      {2, vk::DescriptorType::eStorageBuffer, 1, stages},
      {3, vk::DescriptorType::eCombinedImageSampler, maxNumTextures, stages},
      {5, vk::DescriptorType::eUniformBufferDynamic, 1, stages}};
  if (desc.bindings.contains(4)) {
    bindings.push_back({4, vk::DescriptorType::eStorageBuffer, 1, stages});
  }
  // the pack's declarations must match (a uniform buffer reflects as non-dynamic)
  for (auto const &binding : bindings) {
    auto it = desc.bindings.find(binding.binding);
    auto expected = binding.descriptorType == vk::DescriptorType::eUniformBufferDynamic
                        ? vk::DescriptorType::eUniformBuffer
                        : binding.descriptorType;
    ASSERT(it == desc.bindings.end() || it->second.type == expected,
           "binding " + std::to_string(binding.binding) +
               " of the scene set does not match common/scene.glsl");
  }
  return device.createDescriptorSetLayoutUnique(vk::DescriptorSetLayoutCreateInfo({}, bindings));
}

static vk::UniqueDescriptorSetLayout createCameraDescriptorSetLayout(vk::Device device) {
  auto binding = vk::DescriptorSetLayoutBinding(0, vk::DescriptorType::eUniformBuffer, 1,
                                                vk::ShaderStageFlagBits::eVertex |
                                                    vk::ShaderStageFlagBits::eFragment);
  return device.createDescriptorSetLayoutUnique(vk::DescriptorSetLayoutCreateInfo({}, binding));
}

static vk::UniqueDescriptorSetLayout
createSceneDescriptorSetLayout(vk::Device device,
                               DescriptorSetDescription const &sceneSetDescription) {
  std::vector<vk::DescriptorSetLayoutBinding> bindings;
  std::vector<vk::DescriptorBindingFlags> bindingFlags;
  for (uint32_t bindingIndex = 0; bindingIndex < sceneSetDescription.bindings.size();
       ++bindingIndex) {
    auto const &binding = sceneSetDescription.bindings.at(bindingIndex);
    auto stages = vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment;
    // one flags entry per binding: Vulkan reads bindingFlags in step with bindings
    vk::DescriptorBindingFlags flags{};
    if (binding.type == vk::DescriptorType::eUniformBuffer) {
      bindings.push_back({bindingIndex, binding.type, 1, stages});
    } else if (binding.type == vk::DescriptorType::eCombinedImageSampler) {
      if (binding.dim == 0) {
        bindings.push_back({bindingIndex, vk::DescriptorType::eCombinedImageSampler, 1, stages});
      } else {
        bindings.push_back(
            {bindingIndex, vk::DescriptorType::eCombinedImageSampler, binding.arraySize, stages});
        flags = vk::DescriptorBindingFlagBits::ePartiallyBound;
      }
    } else {
      throw std::runtime_error("invalid scene descriptor set");
    }
    bindingFlags.push_back(flags);
  }
  vk::DescriptorSetLayoutBindingFlagsCreateInfo flagInfo(bindingFlags);
  vk::DescriptorSetLayoutCreateInfo layoutInfo({}, bindings);
  layoutInfo.setPNext(&flagInfo);
  return device.createDescriptorSetLayoutUnique(layoutInfo);
}

static vk::UniqueDescriptorSetLayout createLightDescriptorSetLayout(vk::Device device) {
  auto binding = vk::DescriptorSetLayoutBinding(0, vk::DescriptorType::eUniformBuffer, 1,
                                                vk::ShaderStageFlagBits::eVertex);
  return device.createDescriptorSetLayoutUnique(vk::DescriptorSetLayoutCreateInfo({}, binding));
}

static std::vector<vk::UniqueDescriptorSetLayout>
createTextureDescriptorSetLayouts(vk::Device device,
                                  std::vector<std::shared_ptr<BaseParser>> const &passes) {
  std::vector<vk::UniqueDescriptorSetLayout> textureLayouts;
  for (auto &p : passes) {
    auto types = p->getUniformBindingTypes();
    vk::UniqueDescriptorSetLayout layout{};
    for (auto type : types) {
      if (type == shader::UniformBindingType::eTextures) {
        std::vector<vk::DescriptorSetLayoutBinding> bindings;
        auto texs = p->getInputTextureNames();
        for (uint32_t i = 0; i < texs.size(); ++i) {
          bindings.push_back(
              vk::DescriptorSetLayoutBinding(i, vk::DescriptorType::eCombinedImageSampler, 1,
                                             vk::ShaderStageFlagBits::eFragment));
        }
        layout = device.createDescriptorSetLayoutUnique(
            vk::DescriptorSetLayoutCreateInfo({}, bindings));
        break;
      }
    }
    textureLayouts.push_back(std::move(layout));
  }
  return textureLayouts;
}

static RenderTargetOperation getPrevOperation(optable_t optable, std::string texName,
                                              std::shared_ptr<BaseParser> pass) {
  for (int i = pass->getIndex() - 1; i >= 0; i--) {
    auto op = optable.at(texName)[i];
    if (op != RenderTargetOperation::eNoOp) {
      return op;
    }
  }
  return RenderTargetOperation::eNoOp;
}

static RenderTargetOperation getNextOperation(optable_t optable, std::string texName,
                                              std::shared_ptr<BaseParser> pass) {
  auto ops = optable.at(texName);
  for (uint32_t i = pass->getIndex() + 1; i < ops.size(); i++) {
    auto op = ops.at(i);
    if (op != RenderTargetOperation::eNoOp) {
      return op;
    }
  }
  return RenderTargetOperation::eNoOp;
}

static RenderTargetOperation getLastOperation(optable_t optable, std::string texName) {
  auto ops = optable.at(texName);
  for (int i = ops.size() - 1; i >= 0; i--) {
    auto op = ops.at(i);
    if (op != RenderTargetOperation::eNoOp) {
      return op;
    }
  }
  throw std::runtime_error("invalid last operation on " + texName);
}

static std::vector<std::pair<vk::ImageLayout, vk::ImageLayout>>
getColorAttachmentLayoutsForPass(optable_t const &optable, std::shared_ptr<BaseParser> pass,
                                 std::vector<bool> const &activeOutputs) {
  auto elems = pass->getTextureOutputLayout()->getElementsSorted();
  std::vector<std::pair<vk::ImageLayout, vk::ImageLayout>> result(
      elems.size(), {vk::ImageLayout::eUndefined, vk::ImageLayout::eUndefined});
  for (uint32_t i = 0; i < elems.size(); ++i) {
    ASSERT(elems[i].location == i, "output textures must have consecutive binding locations");
    if (!activeOutputs[i]) {
      continue;
    }
    auto texName = getOutTextureName(elems[i].name);
    auto prevOp = getPrevOperation(optable, texName, pass);
    auto nextOp = getNextOperation(optable, texName, pass);
    if (prevOp == RenderTargetOperation::eNoOp) {
      result[i].first = vk::ImageLayout::eUndefined;
    } else if (prevOp == RenderTargetOperation::eRead) {
      result[i].first = vk::ImageLayout::eShaderReadOnlyOptimal;
    } else {
      result[i].first = vk::ImageLayout::eColorAttachmentOptimal;
    }
    switch (nextOp) {
    case RenderTargetOperation::eNoOp:
      result[i].second = vk::ImageLayout::eColorAttachmentOptimal;
      break;
    case RenderTargetOperation::eRead:
      result[i].second = vk::ImageLayout::eShaderReadOnlyOptimal;
      break;
    case RenderTargetOperation::eColorWrite:
      result[i].second = vk::ImageLayout::eColorAttachmentOptimal;
      break;
    case RenderTargetOperation::eDepthWrite:
      throw std::runtime_error("invalid depth attachment layout");
    }
  }
  return result;
}

static std::pair<vk::ImageLayout, vk::ImageLayout>
getDepthAttachmentLayoutsForPass(optable_t optable, std::shared_ptr<BaseParser> pass,
                                 std::optional<std::string> const &depthName) {
  if (!depthName.has_value()) {
    return {vk::ImageLayout::eUndefined, vk::ImageLayout::eUndefined};
  }
  std::string texName = depthName.value();
  auto prevOp = getPrevOperation(optable, texName, pass);
  auto nextOp = getNextOperation(optable, texName, pass);
  vk::ImageLayout prev = vk::ImageLayout::eUndefined;
  vk::ImageLayout next = vk::ImageLayout::eUndefined;
  switch (prevOp) {
  case RenderTargetOperation::eNoOp:
    prev = vk::ImageLayout::eUndefined;
    break;
  case RenderTargetOperation::eRead:
    prev = vk::ImageLayout::eShaderReadOnlyOptimal;
    break;
  case RenderTargetOperation::eDepthWrite:
    prev = vk::ImageLayout::eDepthStencilAttachmentOptimal;
    break;
  case RenderTargetOperation::eColorWrite:
    throw std::runtime_error("invalid depth attachment layout");
  }
  switch (nextOp) {
  case RenderTargetOperation::eNoOp:
    next = vk::ImageLayout::eDepthStencilAttachmentOptimal;
    break;
  case RenderTargetOperation::eRead:
    next = vk::ImageLayout::eShaderReadOnlyOptimal;
    break;
  case RenderTargetOperation::eDepthWrite:
    next = vk::ImageLayout::eDepthStencilAttachmentOptimal;
    break;
  case RenderTargetOperation::eColorWrite:
    throw std::runtime_error("invalid depth attachment layout");
  }
  return {prev, next};
}

static vk::Format getRenderTargetFormat(RendererConfig const &config,
                                        OutputDataLayout::Element const &element) {
  auto texname = getOutTextureName(element.name);
  if (config.textureFormat.contains(texname)) {
    return config.textureFormat.at(texname);
  }

  if (element.dtype.kind == TypeKind::eFloat) {
    if (element.dtype.shape == 1) {
      return config.colorFormat1;
    }
    if (element.dtype.shape == 4) {
      return config.colorFormat4;
    }
  } else if (element.dtype.kind == TypeKind::eInt) {
    if (element.dtype.shape == 1) {
      return vk::Format::eR32Sint;
    }
    if (element.dtype.shape == 4) {
      return vk::Format::eR32G32B32A32Sint;
    }
  } else if (element.dtype.kind == TypeKind::eUint) {
    if (element.dtype.shape == 1) {
      return vk::Format::eR32Uint;
    }
    if (element.dtype.shape == 4) {
      return vk::Format::eR32G32B32A32Uint;
    }
  }
  throw std::runtime_error(
      "invalid output attachment format (supported: float, float4, int, int4, uint, uint4)");
}

std::future<void> ShaderPackInstance::loadAsync() {
  if (mLoaded) {
    return std::async(std::launch::deferred, []() {});
  }
  return std::async(LAUNCH_ASYNC, [this]() {
    std::lock_guard<std::mutex> lock(mLoadingMutex);
    if (mLoaded) {
      return;
    }

    vk::Device device = mContext->getDevice();

    auto textureOperationTable = generateTextureOperationTable();
    auto inputLayouts = mShaderPack->getShaderInputLayouts();
    auto passes = mShaderPack->getNonShadowPasses();

    // Determine active passes and active color outputs. When requestedTargets is empty, every
    // pass and declared render target stays active (standalone behavior). When non-empty,
    // backward reachability trims passes and attachments that cannot reach any requested target.
    std::set<std::string> allTargets;
    for (auto const &[name, _] : textureOperationTable) {
      allTargets.insert(name);
    }

    mActivePasses.assign(passes.size(), true);
    mActiveColorOutputs.clear();
    mActiveColorOutputs.reserve(passes.size());
    for (auto const &pass : passes) {
      mActiveColorOutputs.emplace_back(pass->getTextureOutputLayout()->elements.size(), true);
    }
    mNeedsPostChain = !mDesc.config->postPasses.empty();

    if (!mDesc.config->requestedTargets.empty()) {
      for (auto const &name : mDesc.config->requestedTargets) {
        if (!allTargets.contains(name)) {
          throw std::runtime_error("requested render target \"" + name +
                                   "\" is not produced by shader pack \"" +
                                   mDesc.config->shaderDir + "\"");
        }
      }

      // Track the latest pass index that consumes each target (passes.size() = final output).
      // Passes execute strictly in order 0..N-1, so one reverse pass finds the exact live set.
      std::unordered_map<std::string, int> neededBefore;
      std::set<std::string> allocatedTargets;
      auto markNeeded = [&](std::string const &target, int beforePass) {
        allocatedTargets.insert(target);
        auto it = neededBefore.find(target);
        if (it == neededBefore.end() || beforePass > it->second) {
          neededBefore[target] = beforePass;
        }
      };

      int const finalSlot = static_cast<int>(passes.size());
      for (auto const &name : mDesc.config->requestedTargets) {
        markNeeded(name, finalSlot);
      }

      mActivePasses.assign(passes.size(), false);
      bool postNeeded = false;
      for (int p = finalSlot - 1; p >= 0; --p) {
        auto const &pass = passes[p];
        auto depthName = getDepthRenderTargetName(*pass);
        auto colorElems = pass->getTextureOutputLayout()->getElementsSorted();

        bool producesNeeded =
            depthName.has_value() && neededBefore.contains(depthName.value()) &&
            neededBefore.at(depthName.value()) > p;
        for (uint32_t outIdx = 0; outIdx < colorElems.size(); ++outIdx) {
          std::string texName = getOutTextureName(colorElems[outIdx].name);
          bool outNeeded = neededBefore.contains(texName) && neededBefore.at(texName) > p;
          mActiveColorOutputs[p][outIdx] = outNeeded;
          producesNeeded |= outNeeded;
        }
        if (!producesNeeded) {
          continue;
        }

        mActivePasses[p] = true;
        if (depthName.has_value()) {
          // Active passes with a depth attachment always bind that depth target and may load
          // earlier passes' depth values, so earlier writers of the same depth target stay live.
          markNeeded(depthName.value(), p);
        }
        for (auto const &inName : pass->getInputTextureNames()) {
          if (allTargets.contains(inName)) {
            markNeeded(inName, p);
          }
          if (inName == kRasterPostResult && !mDesc.config->postPasses.empty()) {
            postNeeded = true;
            if (allTargets.contains(kRasterPostSource)) {
              markNeeded(kRasterPostSource, p);
            }
          }
        }
      }
      mNeedsPostChain = postNeeded;

      // Prune inactive targets, passes, and unused color writes from the operation table so
      // remaining attachment loadOps and final image layouts match the trimmed pass graph.
      for (auto it = textureOperationTable.begin(); it != textureOperationTable.end();) {
        if (!allocatedTargets.contains(it->first)) {
          it = textureOperationTable.erase(it);
        } else {
          ++it;
        }
      }
      for (uint32_t p = 0; p < passes.size(); ++p) {
        if (!mActivePasses[p]) {
          for (auto &[_, ops] : textureOperationTable) {
            ops[p] = RenderTargetOperation::eNoOp;
          }
          continue;
        }
        auto colorElems = passes[p]->getTextureOutputLayout()->getElementsSorted();
        for (uint32_t outIdx = 0; outIdx < colorElems.size(); ++outIdx) {
          if (mActiveColorOutputs[p][outIdx]) {
            continue;
          }
          std::string texName = getOutTextureName(colorElems[outIdx].name);
          auto it = textureOperationTable.find(texName);
          if (it != textureOperationTable.end() &&
              it->second[p] == RenderTargetOperation::eColorWrite) {
            it->second[p] = RenderTargetOperation::eNoOp;
          }
        }
      }
    }

    mNeedsSceneSet = false;
    for (uint32_t passIdx = 0; passIdx < passes.size(); ++passIdx) {
      if (!mActivePasses[passIdx]) {
        continue;
      }
      for (auto type : passes[passIdx]->getUniformBindingTypes()) {
        if (type == UniformBindingType::eScene) {
          mNeedsSceneSet = true;
          break;
        }
      }
      if (mNeedsSceneSet) {
        break;
      }
    }
    mNeedsShadowPass = (mShaderPack->getShadowPass() != nullptr) && mNeedsSceneSet;

    // descriptor set layout
    mSceneSetLayout = createSceneDescriptorSetLayout(device, inputLayouts->sceneSetDescription);
    mGPUSceneSetLayout = createGPUSceneDescriptorSetLayout(
        device, mContext->getMaxNumTextures(), inputLayouts->gpuSceneSetDescription);
    mCameraSetLayout = createCameraDescriptorSetLayout(device);
    mLightSetLayout = createLightDescriptorSetLayout(device);
    mTextureSetLayouts = createTextureDescriptorSetLayouts(device, passes);

    // enable msaa only in the forward pipeline
    vk::SampleCountFlagBits msaa = vk::SampleCountFlagBits::e1;
    if (!mShaderPack->hasDeferredPass()) {
      msaa = mDesc.config->msaa;
    }

    // non shadow
    for (uint32_t passIdx = 0; passIdx < passes.size(); ++passIdx) {
      if (!mActivePasses[passIdx]) {
        mNonShadowPassResources.push_back(PipelineResources{});
        continue;
      }
      auto pass = passes[passIdx];
      std::vector<vk::DescriptorSetLayout> descriptorSetLayouts;
      for (auto type : pass->getUniformBindingTypes()) {
        switch (type) {
        case UniformBindingType::eCamera:
          descriptorSetLayouts.push_back(mCameraSetLayout.get());
          break;
        case UniformBindingType::eGPUScene:
          descriptorSetLayouts.push_back(mGPUSceneSetLayout.get());
          break;
        case UniformBindingType::eScene:
          descriptorSetLayouts.push_back(mSceneSetLayout.get());
          break;
        case UniformBindingType::eTextures:
          descriptorSetLayouts.push_back(mTextureSetLayouts[passIdx].get());
          break;
        default:
          throw std::runtime_error("ShaderManager::createPipelines: not "
                                   "implemented uniform binding type");
        }
      }
      auto colorElems = pass->getTextureOutputLayout()->getElementsSorted();
      std::vector<vk::Format> formats;
      formats.reserve(colorElems.size());
      for (uint32_t outIdx = 0; outIdx < colorElems.size(); ++outIdx) {
        if (mActiveColorOutputs[passIdx][outIdx]) {
          formats.push_back(getRenderTargetFormat(*mDesc.config, colorElems[outIdx]));
        } else {
          formats.push_back(vk::Format::eUndefined);
        }
      }

      // determine whether to use alpha blend
      // TODO: enable alpha based on config
      bool alpha = false;
      if (auto p = std::dynamic_pointer_cast<GbufferPassParser>(pass)) {
        if (!mShaderPack->hasDeferredPass() || p != mShaderPack->getGbufferPasses().at(0)) {
          alpha = true;
        }
      }

      PipelineResources res;
      res.layout = pass->createPipelineLayout(device, descriptorSetLayouts);
      res.renderPass = pass->createRenderPass(
          device, formats, mDesc.config->depthFormat,
          getColorAttachmentLayoutsForPass(textureOperationTable, pass,
                                           mActiveColorOutputs[passIdx]),
          getDepthAttachmentLayoutsForPass(textureOperationTable, pass,
                                           getDepthRenderTargetName(*pass)),
          msaa);
      res.pipeline = pass->createPipeline(
          device, res.layout.get(), res.renderPass.get(), vk::CullModeFlagBits::eBack,
          vk::FrontFace::eCounterClockwise, alpha, msaa, mDesc.specializationConstants);

      mNonShadowPassResources.push_back(std::move(res));
    }

    // shadow
    auto shadowPass = mShaderPack->getShadowPass();
    if (shadowPass && mNeedsShadowPass) {
      std::vector<vk::DescriptorSetLayout> descriptorSetLayouts;
      for (auto type : shadowPass->getUniformBindingTypes()) {
        switch (type) {
        case UniformBindingType::eGPUScene:
          descriptorSetLayouts.push_back(mGPUSceneSetLayout.get());
          break;
        case UniformBindingType::eLight:
          descriptorSetLayouts.push_back(mLightSetLayout.get());
          break;
        case UniformBindingType::eCamera:
        case UniformBindingType::eScene:
          throw std::runtime_error("shadow pass may only use the GPU scene and light buffers");
        default:
          throw std::runtime_error("ShaderManager::createPipelines: not "
                                   "implemented uniform binding type");
        }
      }

      PipelineResources res;
      res.layout = shadowPass->createPipelineLayout(device, descriptorSetLayouts);
      // cleared; the renderer's barriers keep the map in the attachment layout around the pass
      res.renderPass = shadowPass->createRenderPass(
          device, {}, mDesc.config->depthFormat, {},
          {vk::ImageLayout::eUndefined, vk::ImageLayout::eDepthStencilAttachmentOptimal},
          vk::SampleCountFlagBits::e1);
      res.pipeline = shadowPass->createPipeline(
          device, res.layout.get(), res.renderPass.get(), vk::CullModeFlagBits::eFront,
          vk::FrontFace::eCounterClockwise, false, msaa, mDesc.specializationConstants);

      mShadowPassResources = std::move(res);
    }

    // point shadow
    auto pointShadowPass = mShaderPack->getPointShadowPass();
    if (pointShadowPass && mNeedsShadowPass) {
      std::vector<vk::DescriptorSetLayout> descriptorSetLayouts;
      for (auto type : pointShadowPass->getUniformBindingTypes()) {
        switch (type) {
        case UniformBindingType::eGPUScene:
          descriptorSetLayouts.push_back(mGPUSceneSetLayout.get());
          break;
        case UniformBindingType::eLight:
          descriptorSetLayouts.push_back(mLightSetLayout.get());
          break;
        case UniformBindingType::eCamera:
        case UniformBindingType::eScene:
          throw std::runtime_error(
              "pointShadow pass may only use the GPU scene and light buffers");
        default:
          throw std::runtime_error("ShaderManager::createPipelines: not "
                                   "implemented uniform binding type");
        }
      }

      // the point sets load the mesh pass's depth, or clear the map when there is none
      std::pair<vk::ImageLayout, vk::ImageLayout> layouts{
          shadowPass ? vk::ImageLayout::eDepthStencilAttachmentOptimal
                     : vk::ImageLayout::eUndefined,
          vk::ImageLayout::eDepthStencilAttachmentOptimal};

      PipelineResources res;
      res.layout = pointShadowPass->createPipelineLayout(device, descriptorSetLayouts);
      res.renderPass = pointShadowPass->createRenderPass(device, {}, mDesc.config->depthFormat, {},
                                                         layouts, vk::SampleCountFlagBits::e1);
      res.pipeline = pointShadowPass->createPipeline(
          device, res.layout.get(), res.renderPass.get(), vk::CullModeFlagBits::eFront,
          vk::FrontFace::eCounterClockwise, false, msaa, mDesc.specializationConstants);

      mPointShadowPassResources = std::move(res);
    }

    // generate render target formats and resolution scales for active outputs only
    for (uint32_t passIdx = 0; passIdx < passes.size(); ++passIdx) {
      if (!mActivePasses[passIdx]) {
        continue;
      }
      auto pass = passes[passIdx];
      float scale = pass->getResolutionScale();
      auto depthName = getDepthRenderTargetName(*pass);
      if (depthName.has_value()) {
        mRenderTargetFormats[depthName.value()] = mDesc.config->depthFormat;
        mRenderTargetScales[depthName.value()] = scale;
      }
      auto colorElems = pass->getTextureOutputLayout()->getElementsSorted();
      for (uint32_t outIdx = 0; outIdx < colorElems.size(); ++outIdx) {
        if (!mActiveColorOutputs[passIdx][outIdx]) {
          continue;
        }
        std::string texName = getOutTextureName(colorElems[outIdx].name);
        if (texName.ends_with("Depth")) {
          throw std::runtime_error("You are not allowed to name your texture \"*Depth\"");
        }
        vk::Format texFormat = getRenderTargetFormat(*mDesc.config, colorElems[outIdx]);

        if (mRenderTargetFormats.find(texName) != mRenderTargetFormats.end()) {
          if (mRenderTargetFormats.at(texName) != texFormat) {
            throw std::runtime_error("Inconsistent texture format for \"" + texName + "\"");
          }
          if (mRenderTargetScales.at(texName) != scale) {
            throw std::runtime_error("Inconsistent resolution scale for \"" + texName + "\"");
          }
        }
        mRenderTargetFormats[texName] = texFormat;
        mRenderTargetScales[texName] = scale;
      }
    }

    // generate render target final layouts
    for (auto tex : mRenderTargetFormats) {
      auto op = getLastOperation(textureOperationTable, tex.first);
      switch (op) {
      case RenderTargetOperation::eRead:
        mRenderTargetFinalLayouts[tex.first] = vk::ImageLayout::eShaderReadOnlyOptimal;
        break;
      case RenderTargetOperation::eColorWrite:
        mRenderTargetFinalLayouts[tex.first] = vk::ImageLayout::eColorAttachmentOptimal;
        break;
      case RenderTargetOperation::eDepthWrite:
        mRenderTargetFinalLayouts[tex.first] = vk::ImageLayout::eDepthStencilAttachmentOptimal;
        break;
      case RenderTargetOperation::eNoOp:
        throw std::runtime_error("invalid render target");
      }
    }

    mLoaded = true;
  });
}

optable_t ShaderPackInstance::generateTextureOperationTable() const {
  optable_t operationTable;

  // TODO texture format
  std::set<std::string> textureNames;
  std::vector<std::string> textureNamesOrdered;

  auto passes = mShaderPack->getNonShadowPasses();
  for (auto pass : passes) {
    auto depthName = getDepthRenderTargetName(*pass);
    if (depthName.has_value()) {
      if (!textureNames.contains(depthName.value())) {
        textureNames.insert(depthName.value());
        textureNamesOrdered.push_back(depthName.value());
      }
    }
    for (auto &elem : pass->getTextureOutputLayout()->elements) {
      std::string texName = getOutTextureName(elem.second.name);
      if (texName.ends_with("Depth")) {
        throw std::runtime_error("Naming a texture \"*Depth\" is not allowed in a shader pack");
      }
      if (!textureNames.contains(texName)) {
        textureNames.insert(texName);
        textureNamesOrdered.push_back(texName);
      }
    }
  }

  // init op table
  for (auto name : textureNames) {
    operationTable[name] =
        std::vector<RenderTargetOperation>(passes.size(), RenderTargetOperation::eNoOp);
  }

  for (uint32_t passIdx = 0; passIdx < passes.size(); ++passIdx) {
    auto pass = passes[passIdx];
    for (auto name : pass->getInputTextureNames()) {
      if (operationTable.find(name) != operationTable.end()) {
        operationTable.at(name)[passIdx] = RenderTargetOperation::eRead;
      }
      // the post-processing chain runs right before the pass that samples its result, and
      // reads its source there
      if (name == kRasterPostResult && operationTable.contains(kRasterPostSource)) {
        operationTable.at(kRasterPostSource)[passIdx] = RenderTargetOperation::eRead;
      }
    }
    for (auto &name : pass->getColorRenderTargetNames()) {
      operationTable.at(name)[passIdx] = RenderTargetOperation::eColorWrite;
    }
    auto name = getDepthRenderTargetName(*pass);
    if (name.has_value()) {
      operationTable.at(name.value())[passIdx] = RenderTargetOperation::eDepthWrite;
    }
  }

  std::stringstream ss;
  ss << "Operation Table" << std::endl;
  ss << std::setw(20) << ""
     << " ";
  for (auto pass : passes) {
    ss << std::setw(15) << pass->getName() << " ";
  }
  ss << std::endl;

  for (auto &tex : textureNamesOrdered) {
    auto ops = operationTable.at(tex);
    ss << std::setw(20) << tex << " ";
    for (auto &op : ops) {
      if (op == RenderTargetOperation::eNoOp) {
        ss << std::setw(15) << " "
           << " ";
      } else if (op == RenderTargetOperation::eRead) {
        ss << std::setw(15) << "R"
           << " ";
      } else if (op == RenderTargetOperation::eColorWrite) {
        ss << std::setw(15) << "W"
           << " ";
      } else if (op == RenderTargetOperation::eDepthWrite) {
        ss << std::setw(15) << "D"
           << " ";
      }
    }
    ss << std::endl;
  }
  logger::info(ss.str());

  return operationTable;
}

std::optional<std::string>
ShaderPackInstance::getDepthRenderTargetName(BaseParser const &pass) const {
  if (mDesc.config->shareGbufferDepths && dynamic_cast<GbufferPassParser const *>(&pass)) {
    return "GbufferDepth";
  }
  return pass.getDepthRenderTargetName();
}

} // namespace shader
} // namespace svulkan2
