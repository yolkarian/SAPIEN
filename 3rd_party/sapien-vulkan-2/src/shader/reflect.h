#pragma once

#include "svulkan2/common/layout.h"
#include <spirv_cross.hpp>

namespace svulkan2 {

DataType get_data_type(spirv_cross::SPIRType const &type);

spirv_cross::Resource *
find_uniform_by_decoration(spirv_cross::Compiler &compiler,
                           spirv_cross::ShaderResources &resource,
                           uint32_t binding_number, uint32_t set_number);

spirv_cross::Resource *
find_sampler_by_decoration(spirv_cross::Compiler &compiler,
                           spirv_cross::ShaderResources &resource,
                           uint32_t binding_number, uint32_t set_number);

vk::Format get_image_format(spv::ImageFormat format);
} // namespace svulkan2
