#include "svulkan2/shader/shadow.h"
#include "reflect.h"
#include "../common/logger.h"

namespace svulkan2 {
namespace shader {

void ShadowPassParser::reflectSPV() {
  spirv_cross::Compiler vertComp(mVertSPVCode);
  std::vector<DescriptorSetDescription> vertDesc;
  try {
    mVertexInputLayout = parseVertexInput(vertComp);
    for (uint32_t i = 0; i < 4; ++i) {
      vertDesc.push_back(getDescriptorSetDescription(vertComp, i));
    }
  } catch (std::runtime_error const &err) {
    throw std::runtime_error("[vert]" + std::string(err.what()));
  }

  // The fragment stage is optional: without one the pass is the classic vertex-only shadow pass.
  // With one, it merges its sets with the vertex stage's so the same per-draw data (instance and
  // material offsets, textures[]) is visible to both.
  std::vector<DescriptorSetDescription> fragDesc;
  if (!mFragSPVCode.empty()) {
    spirv_cross::Compiler fragComp(mFragSPVCode);
    try {
      for (uint32_t i = 0; i < 4; ++i) {
        fragDesc.push_back(getDescriptorSetDescription(fragComp, i));
      }
    } catch (std::runtime_error const &err) {
      throw std::runtime_error("[frag]" + std::string(err.what()));
    }
  }

  for (uint32_t i = 0, stop = false; i < 4; ++i) {
    bool hasVert = vertDesc[i].type != UniformBindingType::eNone;
    bool hasFrag = !fragDesc.empty() && fragDesc[i].type != UniformBindingType::eNone;
    if (!hasVert && !hasFrag) {
      stop = true;
      continue;
    }
    if (stop == true) {
      throw std::runtime_error("shadow: descriptor sets should use "
                               "consecutive integers starting from 0");
    }
    if (!hasVert) {
      mDescriptorSetDescriptions.push_back(fragDesc[i]);
    } else if (!hasFrag) {
      mDescriptorSetDescriptions.push_back(vertDesc[i]);
    } else {
      mDescriptorSetDescriptions.push_back(vertDesc[i].merge(fragDesc[i]));
    }
  }
  validate();
}

void ShadowPassParser::validate() const {
  for (auto &desc : mDescriptorSetDescriptions) {
    if (desc.type != UniformBindingType::eGPUScene &&
        desc.type != UniformBindingType::eLight) {
      throw std::runtime_error(
          "shadow: only the GPU scene and light buffers are allowed in a shadow pass");
    }
  }
}

std::optional<std::string> ShadowPassParser::getDepthRenderTargetName() const {
  return "ShadowDepth";
}

vk::UniqueRenderPass ShadowPassParser::createRenderPass(
    vk::Device device, std::vector<vk::Format> const &colorFormats,
    vk::Format depthFormat,
    std::vector<std::pair<vk::ImageLayout, vk::ImageLayout>> const
        &colorTargetLayouts,
    std::pair<vk::ImageLayout, vk::ImageLayout> const &depthLayout,
    vk::SampleCountFlagBits sampleCount) const {
  // The renderer keeps the shadow maps in DEPTH_STENCIL_ATTACHMENT_OPTIMAL from one barrier
  // before every shadow pass of a submission to one after them
  // (Renderer::RecordShadowMapBarrier), so this pass neither transitions its map nor depends on
  // the passes around it: the passes of different maps and cascades overlap instead of each
  // waiting for the previous one's depth writes. `depthLayout.first == eUndefined` selects a
  // clear, anything else a load of what an earlier pass of the submission wrote.
  std::vector<vk::AttachmentDescription> attachmentDescriptions;
  attachmentDescriptions.push_back(vk::AttachmentDescription(
      vk::AttachmentDescriptionFlags(), depthFormat, sampleCount,
      depthLayout.first == vk::ImageLayout::eUndefined ? vk::AttachmentLoadOp::eClear
                                                       : vk::AttachmentLoadOp::eLoad,
      vk::AttachmentStoreOp::eStore, vk::AttachmentLoadOp::eDontCare,
      vk::AttachmentStoreOp::eDontCare, vk::ImageLayout::eDepthStencilAttachmentOptimal,
      vk::ImageLayout::eDepthStencilAttachmentOptimal));

  vk::AttachmentReference depthAttachment(0, vk::ImageLayout::eDepthStencilAttachmentOptimal);

  vk::SubpassDescription subpassDescription({}, vk::PipelineBindPoint::eGraphics, 0, nullptr, 0,
                                            nullptr, nullptr, &depthAttachment);

  return device.createRenderPassUnique(vk::RenderPassCreateInfo(
      {}, attachmentDescriptions.size(), attachmentDescriptions.data(), 1, &subpassDescription));
}

vk::UniquePipeline ShadowPassParser::createPipeline(
    vk::Device device, vk::PipelineLayout layout, vk::RenderPass renderPass,
    vk::CullModeFlags cullMode, vk::FrontFace frontFace, bool alphaBlend,
    vk::SampleCountFlagBits sampleCount,
    std::map<std::string, SpecializationConstantValue> const
        &specializationConstantInfo) const {

  // shaders
  vk::UniquePipelineCache pipelineCache =
      device.createPipelineCacheUnique(vk::PipelineCacheCreateInfo());
  auto vsm = device.createShaderModuleUnique(
      {{}, mVertSPVCode.size() * sizeof(uint32_t), mVertSPVCode.data()});

  std::vector<vk::PipelineShaderStageCreateInfo> pipelineShaderStageCreateInfos{
      vk::PipelineShaderStageCreateInfo(vk::PipelineShaderStageCreateFlags(),
                                        vk::ShaderStageFlagBits::eVertex, vsm.get(), "main",
                                        nullptr)};
  vk::UniqueShaderModule fsm;
  if (!mFragSPVCode.empty()) {
    fsm = device.createShaderModuleUnique(
        {{}, mFragSPVCode.size() * sizeof(uint32_t), mFragSPVCode.data()});
    pipelineShaderStageCreateInfos.emplace_back(vk::PipelineShaderStageCreateFlags(),
                                                vk::ShaderStageFlagBits::eFragment, fsm.get(),
                                                "main", nullptr);
  }

  // vertex input
  auto vertexInputBindingDescriptions =
      mVertexInputLayout->computeVertexInputBindingDescriptions();
  auto vertexInputAttributeDescriptions =
      mVertexInputLayout->computeVertexInputAttributesDescriptions();
  vk::PipelineVertexInputStateCreateInfo pipelineVertexInputStateCreateInfo;
  pipelineVertexInputStateCreateInfo.vertexBindingDescriptionCount =
      vertexInputBindingDescriptions.size();
  pipelineVertexInputStateCreateInfo.pVertexBindingDescriptions =
      vertexInputBindingDescriptions.data();
  pipelineVertexInputStateCreateInfo.vertexAttributeDescriptionCount =
      vertexInputAttributeDescriptions.size();
  pipelineVertexInputStateCreateInfo.pVertexAttributeDescriptions =
      vertexInputAttributeDescriptions.data();

  // input assembly
  vk::PipelineInputAssemblyStateCreateInfo pipelineInputAssemblyStateCreateInfo(
      vk::PipelineInputAssemblyStateCreateFlags(),
      vk::PrimitiveTopology::eTriangleList);

  // viewport
  vk::PipelineViewportStateCreateInfo pipelineViewportStateCreateInfo(
      vk::PipelineViewportStateCreateFlags(), 1, nullptr, 1, nullptr);

  // rasterization
  vk::PipelineRasterizationStateCreateInfo pipelineRasterizationStateCreateInfo(
      vk::PipelineRasterizationStateCreateFlags(), false, false,
      vk::PolygonMode::eFill, cullMode, frontFace, false, 0.0f, 0.0f, 0.0f,
      1.0f);

  // multisample
  vk::PipelineMultisampleStateCreateInfo pipelineMultisampleStateCreateInfo{
      {}, sampleCount};

  // stencil
  vk::StencilOpState stencilOpState{};
  vk::PipelineDepthStencilStateCreateInfo pipelineDepthStencilStateCreateInfo(
      vk::PipelineDepthStencilStateCreateFlags(), true, true,
      vk::CompareOp::eLessOrEqual, false, false, stencilOpState,
      stencilOpState);

  // dynamic
  vk::DynamicState dynamicStates[2] = {vk::DynamicState::eViewport,
                                       vk::DynamicState::eScissor};
  vk::PipelineDynamicStateCreateInfo pipelineDynamicStateCreateInfo(
      vk::PipelineDynamicStateCreateFlags(), 2, dynamicStates);

  vk::GraphicsPipelineCreateInfo graphicsPipelineCreateInfo(
      vk::PipelineCreateFlags(), pipelineShaderStageCreateInfos.size(),
      pipelineShaderStageCreateInfos.data(),
      &pipelineVertexInputStateCreateInfo,
      &pipelineInputAssemblyStateCreateInfo, nullptr,
      &pipelineViewportStateCreateInfo, &pipelineRasterizationStateCreateInfo,
      &pipelineMultisampleStateCreateInfo, &pipelineDepthStencilStateCreateInfo,
      nullptr, &pipelineDynamicStateCreateInfo, layout, renderPass);
  return device
      .createGraphicsPipelineUnique(pipelineCache.get(),
                                    graphicsPipelineCreateInfo)
      .value;
}

std::vector<UniformBindingType>
ShadowPassParser::getUniformBindingTypes() const {
  std::vector<UniformBindingType> result;
  for (auto &desc : mDescriptorSetDescriptions) {
    result.push_back(desc.type);
  }
  return result;
}

} // namespace shader
} // namespace svulkan2
