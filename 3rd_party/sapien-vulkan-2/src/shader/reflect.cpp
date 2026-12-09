#include "reflect.h"
#include <stdexcept>

namespace svulkan2 {

DataType get_data_type(spirv_cross::SPIRType const &type) {
  uint32_t shape = type.vecsize * type.columns;
  switch (type.basetype) {
  case spirv_cross::SPIRType::Struct:
    return DataType::STRUCT();
  case spirv_cross::SPIRType::SByte:
    return {shape, TypeKind::eInt, 1};
  case spirv_cross::SPIRType::Short:
    return {shape, TypeKind::eInt, 2};
  case spirv_cross::SPIRType::Int:
    return {shape, TypeKind::eInt, 4};
  case spirv_cross::SPIRType::Int64:
    return {shape, TypeKind::eInt, 8};

  case spirv_cross::SPIRType::UByte:
    return {shape, TypeKind::eUint, 1};
  case spirv_cross::SPIRType::UShort:
    return {shape, TypeKind::eUint, 2};
  case spirv_cross::SPIRType::UInt:
    return {shape, TypeKind::eUint, 4};
  case spirv_cross::SPIRType::UInt64:
    return {shape, TypeKind::eUint, 8};

  case spirv_cross::SPIRType::Half:
    return {shape, TypeKind::eFloat, 2};
  case spirv_cross::SPIRType::Float:
    return {shape, TypeKind::eFloat, 4};
  case spirv_cross::SPIRType::Double:
    return {shape, TypeKind::eFloat, 8};
  default:
    throw std::runtime_error("unsupported type");
  }
}

spirv_cross::Resource *find_uniform_by_decoration(spirv_cross::Compiler &compiler,
                                                  spirv_cross::ShaderResources &resource,
                                                  uint32_t binding_number, uint32_t set_number) {

  for (auto &r : resource.uniform_buffers) {
    if (compiler.get_decoration(r.id, spv::Decoration::DecorationBinding) == binding_number &&
        compiler.get_decoration(r.id, spv::Decoration::DecorationDescriptorSet) == set_number) {
      return &r;
    }
  }
  return nullptr;
}

spirv_cross::Resource *find_sampler_by_decoration(spirv_cross::Compiler &compiler,
                                                  spirv_cross::ShaderResources &resource,
                                                  uint32_t binding_number, uint32_t set_number) {

  for (auto &r : resource.sampled_images) {
    if (compiler.get_decoration(r.id, spv::Decoration::DecorationBinding) == binding_number &&
        compiler.get_decoration(r.id, spv::Decoration::DecorationDescriptorSet) == set_number) {
      return &r;
    }
  }
  return nullptr;
}

vk::Format get_image_format(spv::ImageFormat format) {
  switch (format) {
  case spv::ImageFormat::ImageFormatUnknown:
    return vk::Format::eUndefined;

  case spv::ImageFormat::ImageFormatRgba32f:
    return vk::Format::eR32G32B32A32Sfloat;
  case spv::ImageFormat::ImageFormatRg32f:
    return vk::Format::eR32G32Sfloat;
  case spv::ImageFormat::ImageFormatR32f:
    return vk::Format::eR32Sfloat;

  case spv::ImageFormat::ImageFormatRgba16f:
    return vk::Format::eR16G16B16A16Sfloat;
  case spv::ImageFormat::ImageFormatRg16f:
    return vk::Format::eR16G16Sfloat;
  case spv::ImageFormat::ImageFormatR16f:
    return vk::Format::eR16Sfloat;

  case spv::ImageFormat::ImageFormatRgba32i:
    return vk::Format::eR32G32B32A32Sint;
  case spv::ImageFormat::ImageFormatRgba32ui:
    return vk::Format::eR32G32B32A32Uint;

  case spv::ImageFormat::ImageFormatRgba8:
    return vk::Format::eR8G8B8A8Unorm;
  case spv::ImageFormat::ImageFormatR8:
    return vk::Format::eR8Unorm;

  default:
    throw std::runtime_error("Unsupported spirv format.");
  }
}

} // namespace svulkan2
