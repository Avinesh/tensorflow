/* Copyright 2026 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "Eigen/Core"  // from @eigen_archive
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "tensorflow/compiler/mlir/lite/schema/schema_conversion_utils.h"
#include "tensorflow/lite/core/c/common.h"
#include "tensorflow/lite/core/interpreter_builder.h"
#include "tensorflow/lite/core/kernels/register.h"
#include "tensorflow/lite/core/subgraph.h"
#include "tensorflow/lite/delegates/xnnpack/xnnpack_delegate.h"
#include "tensorflow/lite/interpreter.h"
#include "tensorflow/lite/model_builder.h"
#include "tensorflow/lite/mutable_op_resolver.h"
#include "tensorflow/lite/op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/version.h"

namespace tflite {
namespace xnnpack {
namespace {

using DelegatePtr =
    std::unique_ptr<TfLiteDelegate, decltype(&TfLiteXNNPackDelegateDelete)>;

DelegatePtr MakeXnnpackDelegate(uint32_t extra_flags = 0) {
  TfLiteXNNPackDelegateOptions options = TfLiteXNNPackDelegateOptionsDefault();
  options.flags |= TFLITE_XNNPACK_DELEGATE_FLAG_QS8 |
                   TFLITE_XNNPACK_DELEGATE_FLAG_QU8 | extra_flags;
  return DelegatePtr(TfLiteXNNPackDelegateCreate(&options),
                     &TfLiteXNNPackDelegateDelete);
}

std::vector<char> FinishModel(
    flatbuffers::FlatBufferBuilder& builder,
    const std::vector<flatbuffers::Offset<OperatorCode>>& op_codes,
    const std::vector<flatbuffers::Offset<SubGraph>>& subgraphs,
    const std::vector<flatbuffers::Offset<Buffer>>& buffers) {
  auto model = CreateModel(builder, TFLITE_SCHEMA_VERSION,
                           builder.CreateVector(op_codes),
                           builder.CreateVector(subgraphs),
                           builder.CreateString("cast_and_dead_subgraph_test"),
                           builder.CreateVector(buffers));
  builder.Finish(model, ModelIdentifier());
  const char* data = reinterpret_cast<const char*>(builder.GetBufferPointer());
  return std::vector<char>(data, data + builder.GetSize());
}

std::unique_ptr<Interpreter> BuildInterpreter(const std::vector<char>& buffer,
                                              const OpResolver& resolver,
                                              TfLiteDelegate* delegate) {
  auto model =
      FlatBufferModel::VerifyAndBuildFromBuffer(buffer.data(), buffer.size());
  if (model == nullptr) {
    return nullptr;
  }
  std::unique_ptr<Interpreter> interpreter;
  if (InterpreterBuilder(*model, resolver)(&interpreter) != kTfLiteOk ||
      interpreter == nullptr) {
    return nullptr;
  }
  if (delegate != nullptr &&
      interpreter->ModifyGraphWithDelegate(delegate) != kTfLiteOk) {
    return nullptr;
  }
  if (interpreter->AllocateTensors() != kTfLiteOk) {
    return nullptr;
  }
  return interpreter;
}

int CountXnnpackPartitions(const Interpreter& interpreter,
                           int subgraph_idx = 0) {
  const Subgraph* sg = interpreter.subgraph(subgraph_idx);
  int count = 0;
  for (int node_idx : sg->execution_plan()) {
    const auto* pair = sg->node_and_registration(node_idx);
    if (pair != nullptr && pair->second.custom_name != nullptr &&
        std::strcmp(pair->second.custom_name, "TfLiteXNNPackDelegate") == 0) {
      ++count;
    }
  }
  return count;
}

bool IsFullyDelegated(const Interpreter& interpreter, int subgraph_idx = 0) {
  const Subgraph* sg = interpreter.subgraph(subgraph_idx);
  return sg->execution_plan().size() == 1 &&
         CountXnnpackPartitions(interpreter, subgraph_idx) == 1;
}

std::vector<char> CreateSingleCastModel(
    const std::vector<int32_t>& shape, TensorType in_type, TensorType out_type,
    const std::vector<uint8_t>* const_input = nullptr,
    bool quantized_in = false, float in_scale = 0.25f, int64_t in_zp = 0) {
  flatbuffers::FlatBufferBuilder builder;
  std::vector<flatbuffers::Offset<OperatorCode>> op_codes = {
      CreateOperatorCode(builder, BuiltinOperator_CAST),
  };
  std::vector<flatbuffers::Offset<Buffer>> buffers = {
      CreateBuffer(builder, builder.CreateVector<uint8_t>({})),
  };
  uint32_t in_buf_idx = 0;
  if (const_input != nullptr) {
    in_buf_idx = 1;
    buffers.push_back(
        CreateBuffer(builder, builder.CreateVector(*const_input)));
  }
  flatbuffers::Offset<QuantizationParameters> in_quant = 0;
  if (quantized_in) {
    in_quant = CreateQuantizationParameters(
        builder, /*min=*/0, /*max=*/0, builder.CreateVector<float>({in_scale}),
        builder.CreateVector<int64_t>({in_zp}));
  }
  std::vector<flatbuffers::Offset<Tensor>> tensors = {
      CreateTensor(builder, builder.CreateVector(shape), in_type, in_buf_idx,
                   /*name=*/0, in_quant),
      CreateTensor(builder, builder.CreateVector(shape), out_type, 0),
  };
  auto cast_opts = CreateCastOptions(builder, in_type, out_type).Union();
  std::vector<flatbuffers::Offset<Operator>> ops = {
      CreateOperator(builder, 0, builder.CreateVector<int32_t>({0}),
                     builder.CreateVector<int32_t>({1}),
                     BuiltinOptions_CastOptions, cast_opts),
  };
  std::vector<int32_t> sg_inputs;
  if (const_input == nullptr) {
    sg_inputs.push_back(0);
  }
  auto sg = CreateSubGraph(
      builder, builder.CreateVector(tensors), builder.CreateVector(sg_inputs),
      builder.CreateVector<int32_t>({1}), builder.CreateVector(ops));
  return FinishModel(builder, op_codes, {sg}, buffers);
}

uint16_t FloatToHalfBits(float v) {
  Eigen::half h(v);
  uint16_t bits = 0;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
}

float HalfBitsToFloat(uint16_t bits) {
  Eigen::half h;
  std::memcpy(&h, &bits, sizeof(bits));
  return static_cast<float>(h);
}

void ExpectFloatCloseOrSpecial(float actual, float expected, float tol = 0.0f) {
  if (std::isnan(expected)) {
    EXPECT_TRUE(std::isnan(actual));
  } else if (std::isinf(expected)) {
    EXPECT_TRUE(std::isinf(actual));
    EXPECT_EQ(std::signbit(actual), std::signbit(expected));
  } else if (expected == 0.0f) {
    EXPECT_EQ(actual, 0.0f);
    EXPECT_EQ(std::signbit(actual), std::signbit(expected));
  } else if (tol == 0.0f) {
    EXPECT_FLOAT_EQ(actual, expected);
  } else {
    EXPECT_NEAR(actual, expected, tol);
  }
}

TEST(CastAndDeadSubgraphTest, Float32ToFloat16EdgeValues) {
  ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  const std::vector<float> input = {
      0.0f,
      -0.0f,
      1.0f,
      -2.5f,
      3.1415926f,
      6.1035156e-5f,  // smallest normal FP16
      5.9604645e-8f,  // smallest subnormal FP16
      65504.0f,       // max finite FP16
      100000.0f,      // overflow to +inf
      -100000.0f,     // overflow to -inf
      std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::quiet_NaN(),
  };
  auto model = CreateSingleCastModel({static_cast<int32_t>(input.size())},
                                     TensorType_FLOAT32, TensorType_FLOAT16);
  auto delegate = MakeXnnpackDelegate();
  auto interp = BuildInterpreter(model, resolver, delegate.get());
  auto ref = BuildInterpreter(model, resolver, /*delegate=*/nullptr);
  ASSERT_NE(interp, nullptr);
  ASSERT_NE(ref, nullptr);
  EXPECT_TRUE(IsFullyDelegated(*interp));

  std::memcpy(interp->typed_input_tensor<float>(0), input.data(),
              input.size() * sizeof(float));
  std::memcpy(ref->typed_input_tensor<float>(0), input.data(),
              input.size() * sizeof(float));
  ASSERT_EQ(interp->Invoke(), kTfLiteOk);
  ASSERT_EQ(ref->Invoke(), kTfLiteOk);

  const auto* out =
      reinterpret_cast<const uint16_t*>(interp->output_tensor(0)->data.raw);
  const auto* exp =
      reinterpret_cast<const uint16_t*>(ref->output_tensor(0)->data.raw);
  for (size_t i = 0; i < input.size(); ++i) {
    ExpectFloatCloseOrSpecial(HalfBitsToFloat(out[i]), HalfBitsToFloat(exp[i]));
  }
}

TEST(CastAndDeadSubgraphTest, Float16ToFloat32EdgeValues) {
  ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  const std::vector<uint16_t> input = {
      0x0000,  // +0.0
      0x8000,  // -0.0
      0x0001,  // smallest subnormal
      0x0400,  // smallest normal
      0x3C00,  // 1.0
      0xC200,  // -3.0
      0x7BFF,  // 65504.0
      0xFBFF,  // -65504.0
      0x7C00,  // +inf
      0xFC00,  // -inf
      0x7E00,  // qNaN
  };
  auto model = CreateSingleCastModel({static_cast<int32_t>(input.size())},
                                     TensorType_FLOAT16, TensorType_FLOAT32);
  auto delegate = MakeXnnpackDelegate();
  auto interp = BuildInterpreter(model, resolver, delegate.get());
  auto ref = BuildInterpreter(model, resolver, /*delegate=*/nullptr);
  ASSERT_NE(interp, nullptr);
  ASSERT_NE(ref, nullptr);
  EXPECT_TRUE(IsFullyDelegated(*interp));

  std::memcpy(interp->input_tensor(0)->data.raw, input.data(),
              input.size() * sizeof(uint16_t));
  std::memcpy(ref->input_tensor(0)->data.raw, input.data(),
              input.size() * sizeof(uint16_t));
  ASSERT_EQ(interp->Invoke(), kTfLiteOk);
  ASSERT_EQ(ref->Invoke(), kTfLiteOk);

  const float* out = interp->typed_output_tensor<float>(0);
  const float* exp = ref->typed_output_tensor<float>(0);
  for (size_t i = 0; i < input.size(); ++i) {
    ExpectFloatCloseOrSpecial(out[i], exp[i]);
  }
}

TEST(CastAndDeadSubgraphTest, IdentityFloatCasts) {
  ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  {
    auto model =
        CreateSingleCastModel({2, 3}, TensorType_FLOAT32, TensorType_FLOAT32);
    auto delegate = MakeXnnpackDelegate();
    auto interp = BuildInterpreter(model, resolver, delegate.get());
    ASSERT_NE(interp, nullptr);
    EXPECT_TRUE(IsFullyDelegated(*interp));
    const std::vector<float> in = {-3.5f, -0.0f, 0.0f, 1.25f, 42.0f, 1e-6f};
    std::memcpy(interp->typed_input_tensor<float>(0), in.data(),
                in.size() * sizeof(float));
    ASSERT_EQ(interp->Invoke(), kTfLiteOk);
    const float* out = interp->typed_output_tensor<float>(0);
    for (size_t i = 0; i < in.size(); ++i) {
      ExpectFloatCloseOrSpecial(out[i], in[i]);
    }
  }
  {
    auto model =
        CreateSingleCastModel({2, 3}, TensorType_FLOAT16, TensorType_FLOAT16);
    auto delegate = MakeXnnpackDelegate();
    auto interp = BuildInterpreter(model, resolver, delegate.get());
    ASSERT_NE(interp, nullptr);
    EXPECT_TRUE(IsFullyDelegated(*interp));
    const std::vector<uint16_t> in = {
        FloatToHalfBits(-3.5f), FloatToHalfBits(-0.0f), FloatToHalfBits(0.0f),
        FloatToHalfBits(1.25f), FloatToHalfBits(42.0f), FloatToHalfBits(0.5f),
    };
    std::memcpy(interp->input_tensor(0)->data.raw, in.data(),
                in.size() * sizeof(uint16_t));
    ASSERT_EQ(interp->Invoke(), kTfLiteOk);
    const auto* out =
        reinterpret_cast<const uint16_t*>(interp->output_tensor(0)->data.raw);
    for (size_t i = 0; i < in.size(); ++i) {
      EXPECT_EQ(out[i], in[i]);
    }
  }
}

TEST(CastAndDeadSubgraphTest, ZeroDimScalarAndMultiDim) {
  ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  for (const std::vector<int32_t>& shape :
       std::vector<std::vector<int32_t>>{{}, {2, 3, 4, 5}}) {
    size_t num_elems = 1;
    for (int32_t d : shape) num_elems *= static_cast<size_t>(d);

    auto f32_to_f16 =
        CreateSingleCastModel(shape, TensorType_FLOAT32, TensorType_FLOAT16);
    auto delegate = MakeXnnpackDelegate();
    auto interp = BuildInterpreter(f32_to_f16, resolver, delegate.get());
    ASSERT_NE(interp, nullptr);
    EXPECT_TRUE(IsFullyDelegated(*interp));
    float* in_ptr = interp->typed_input_tensor<float>(0);
    for (size_t i = 0; i < num_elems; ++i) {
      in_ptr[i] = static_cast<float>(static_cast<int>(i) - 30) * 0.25f;
    }
    ASSERT_EQ(interp->Invoke(), kTfLiteOk);
    const auto* out_h =
        reinterpret_cast<const uint16_t*>(interp->output_tensor(0)->data.raw);
    for (size_t i = 0; i < num_elems; ++i) {
      EXPECT_EQ(out_h[i], FloatToHalfBits(in_ptr[i]));
    }

    auto f16_to_f32 =
        CreateSingleCastModel(shape, TensorType_FLOAT16, TensorType_FLOAT32);
    auto delegate2 = MakeXnnpackDelegate();
    auto interp2 = BuildInterpreter(f16_to_f32, resolver, delegate2.get());
    ASSERT_NE(interp2, nullptr);
    EXPECT_TRUE(IsFullyDelegated(*interp2));
    auto* in_h =
        reinterpret_cast<uint16_t*>(interp2->input_tensor(0)->data.raw);
    for (size_t i = 0; i < num_elems; ++i) {
      in_h[i] = FloatToHalfBits(static_cast<float>(i) * 0.5f - 10.0f);
    }
    ASSERT_EQ(interp2->Invoke(), kTfLiteOk);
    const float* out_f = interp2->typed_output_tensor<float>(0);
    for (size_t i = 0; i < num_elems; ++i) {
      EXPECT_FLOAT_EQ(out_f[i], HalfBitsToFloat(in_h[i]));
    }
  }
}

TEST(CastAndDeadSubgraphTest, DynamicShapeResize) {
  ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  auto model =
      CreateSingleCastModel({1, 4}, TensorType_FLOAT16, TensorType_FLOAT32);
  auto delegate = MakeXnnpackDelegate();
  auto interp = BuildInterpreter(model, resolver, delegate.get());
  ASSERT_NE(interp, nullptr);
  EXPECT_TRUE(IsFullyDelegated(*interp));

  ASSERT_EQ(interp->ResizeInputTensor(interp->inputs()[0], {3, 7}), kTfLiteOk);
  ASSERT_EQ(interp->AllocateTensors(), kTfLiteOk);
  auto* in = reinterpret_cast<uint16_t*>(interp->input_tensor(0)->data.raw);
  for (int i = 0; i < 21; ++i) {
    in[i] = FloatToHalfBits(static_cast<float>(i - 10) * 0.5f);
  }
  ASSERT_EQ(interp->Invoke(), kTfLiteOk);
  const float* out = interp->typed_output_tensor<float>(0);
  for (int i = 0; i < 21; ++i) {
    EXPECT_FLOAT_EQ(out[i], HalfBitsToFloat(in[i]));
  }
}

TEST(CastAndDeadSubgraphTest, MixedPrecisionChainMergesAndForceFp16) {
  ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  // Build: ADD(F16) -> CAST(F16->F32) -> ABS(F32) -> CAST(F32->F16) -> NEG(F16)
  // Expect all 5 ops to merge into a single XNNPACK delegate kernel.
  flatbuffers::FlatBufferBuilder builder;
  std::vector<flatbuffers::Offset<OperatorCode>> op_codes = {
      CreateOperatorCode(builder, BuiltinOperator_ADD),
      CreateOperatorCode(builder, BuiltinOperator_CAST),
      CreateOperatorCode(builder, BuiltinOperator_ABS),
      CreateOperatorCode(builder, BuiltinOperator_NEG),
  };
  std::vector<flatbuffers::Offset<Buffer>> buffers = {
      CreateBuffer(builder, builder.CreateVector<uint8_t>({})),
  };
  auto shape = builder.CreateVector<int32_t>({2, 8});
  std::vector<flatbuffers::Offset<Tensor>> tensors = {
      CreateTensor(builder, shape, TensorType_FLOAT16, 0),
      CreateTensor(builder, shape, TensorType_FLOAT16, 0),
      CreateTensor(builder, shape, TensorType_FLOAT16, 0),
      CreateTensor(builder, shape, TensorType_FLOAT32, 0),
      CreateTensor(builder, shape, TensorType_FLOAT32, 0),
      CreateTensor(builder, shape, TensorType_FLOAT16, 0),
      CreateTensor(builder, shape, TensorType_FLOAT16, 0),
  };
  std::vector<flatbuffers::Offset<Operator>> ops = {
      CreateOperator(builder, 0, builder.CreateVector<int32_t>({0, 1}),
                     builder.CreateVector<int32_t>({2}),
                     BuiltinOptions_AddOptions,
                     CreateAddOptions(builder).Union()),
      CreateOperator(
          builder, 1, builder.CreateVector<int32_t>({2}),
          builder.CreateVector<int32_t>({3}), BuiltinOptions_CastOptions,
          CreateCastOptions(builder, TensorType_FLOAT16, TensorType_FLOAT32)
              .Union()),
      CreateOperator(builder, 2, builder.CreateVector<int32_t>({3}),
                     builder.CreateVector<int32_t>({4})),
      CreateOperator(
          builder, 1, builder.CreateVector<int32_t>({4}),
          builder.CreateVector<int32_t>({5}), BuiltinOptions_CastOptions,
          CreateCastOptions(builder, TensorType_FLOAT32, TensorType_FLOAT16)
              .Union()),
      CreateOperator(builder, 3, builder.CreateVector<int32_t>({5}),
                     builder.CreateVector<int32_t>({6})),
  };
  auto sg = CreateSubGraph(builder, builder.CreateVector(tensors),
                           builder.CreateVector<int32_t>({0, 1}),
                           builder.CreateVector<int32_t>({6}),
                           builder.CreateVector(ops));
  auto model = FinishModel(builder, op_codes, {sg}, buffers);

  auto ref = BuildInterpreter(model, resolver, /*delegate=*/nullptr);
  ASSERT_NE(ref, nullptr);
  for (uint32_t flags :
       std::vector<uint32_t>{0, TFLITE_XNNPACK_DELEGATE_FLAG_FORCE_FP16}) {
    auto delegate = MakeXnnpackDelegate(flags);
    auto interp = BuildInterpreter(model, resolver, delegate.get());
    ASSERT_NE(interp, nullptr);
    EXPECT_TRUE(IsFullyDelegated(*interp));

    auto* a = reinterpret_cast<uint16_t*>(interp->input_tensor(0)->data.raw);
    auto* b = reinterpret_cast<uint16_t*>(interp->input_tensor(1)->data.raw);
    auto* ra = reinterpret_cast<uint16_t*>(ref->input_tensor(0)->data.raw);
    auto* rb = reinterpret_cast<uint16_t*>(ref->input_tensor(1)->data.raw);
    for (int i = 0; i < 16; ++i) {
      a[i] = ra[i] = FloatToHalfBits(static_cast<float>(i - 8) * 0.5f);
      b[i] = rb[i] = FloatToHalfBits(static_cast<float>(3 - i) * 0.25f);
    }
    ASSERT_EQ(interp->Invoke(), kTfLiteOk);
    ASSERT_EQ(ref->Invoke(), kTfLiteOk);
    const auto* out =
        reinterpret_cast<const uint16_t*>(interp->output_tensor(0)->data.raw);
    const auto* exp =
        reinterpret_cast<const uint16_t*>(ref->output_tensor(0)->data.raw);
    for (int i = 0; i < 16; ++i) {
      EXPECT_NEAR(HalfBitsToFloat(out[i]), HalfBitsToFloat(exp[i]), 1e-2f);
    }
  }

  // Also test single-op F32->F16 and F16->F32 casts under FORCE_FP16.
  for (auto [in_t, out_t] : std::vector<std::pair<TensorType, TensorType>>{
           {TensorType_FLOAT32, TensorType_FLOAT16},
           {TensorType_FLOAT16, TensorType_FLOAT32},
           {TensorType_FLOAT32, TensorType_FLOAT32},
           {TensorType_FLOAT16, TensorType_FLOAT16}}) {
    auto single = CreateSingleCastModel({4}, in_t, out_t);
    auto delegate =
        MakeXnnpackDelegate(TFLITE_XNNPACK_DELEGATE_FLAG_FORCE_FP16);
    auto interp = BuildInterpreter(single, resolver, delegate.get());
    ASSERT_NE(interp, nullptr);
    EXPECT_TRUE(IsFullyDelegated(*interp));
    if (in_t == TensorType_FLOAT32) {
      float* p = interp->typed_input_tensor<float>(0);
      p[0] = -2.0f;
      p[1] = 0.0f;
      p[2] = 1.5f;
      p[3] = 3.25f;
    } else {
      auto* p = reinterpret_cast<uint16_t*>(interp->input_tensor(0)->data.raw);
      p[0] = FloatToHalfBits(-2.0f);
      p[1] = FloatToHalfBits(0.0f);
      p[2] = FloatToHalfBits(1.5f);
      p[3] = FloatToHalfBits(3.25f);
    }
    ASSERT_EQ(interp->Invoke(), kTfLiteOk);
    const std::vector<float> expected = {-2.0f, 0.0f, 1.5f, 3.25f};
    for (int i = 0; i < 4; ++i) {
      float actual = (out_t == TensorType_FLOAT32)
                         ? interp->typed_output_tensor<float>(0)[i]
                         : HalfBitsToFloat(reinterpret_cast<const uint16_t*>(
                               interp->output_tensor(0)->data.raw)[i]);
      EXPECT_FLOAT_EQ(actual, expected[i]);
    }
  }
}

TEST(CastAndDeadSubgraphTest, RejectsConstantAndNonFloatCasts) {
  ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;

  // Constant MmapRo FP32 -> FP16 must stay non-delegated.
  const std::vector<float> const_f32 = {1.0f, -2.0f, 3.0f, 4.0f};
  std::vector<uint8_t> const_bytes(const_f32.size() * sizeof(float));
  std::memcpy(const_bytes.data(), const_f32.data(), const_bytes.size());
  {
    auto model = CreateSingleCastModel({4}, TensorType_FLOAT32,
                                       TensorType_FLOAT16, &const_bytes);
    auto delegate = MakeXnnpackDelegate();
    auto interp = BuildInterpreter(model, resolver, delegate.get());
    ASSERT_NE(interp, nullptr);
    EXPECT_EQ(CountXnnpackPartitions(*interp), 0);
    ASSERT_EQ(interp->Invoke(), kTfLiteOk);
  }

  // Non-float casts (INT32, INT8, UINT8, BOOL, INT64, FLOAT64) must stay
  // non-delegated.
  struct Case {
    TensorType in_type;
    TensorType out_type;
    bool quantized;
  };
  const std::vector<Case> cases = {
      {TensorType_INT32, TensorType_FLOAT32, false},
      {TensorType_FLOAT32, TensorType_INT32, false},
      {TensorType_INT8, TensorType_FLOAT32, false},
      {TensorType_INT8, TensorType_FLOAT32, true},
      {TensorType_UINT8, TensorType_FLOAT32, true},
      {TensorType_BOOL, TensorType_FLOAT32, false},
      {TensorType_FLOAT32, TensorType_BOOL, false},
      {TensorType_INT64, TensorType_FLOAT32, false},
      {TensorType_FLOAT64, TensorType_FLOAT32, false},
  };
  for (const Case& c : cases) {
    auto model = CreateSingleCastModel({4}, c.in_type, c.out_type,
                                       /*const_input=*/nullptr, c.quantized);
    auto delegate = MakeXnnpackDelegate();
    auto interp = BuildInterpreter(model, resolver, delegate.get());
    ASSERT_NE(interp, nullptr);
    EXPECT_EQ(CountXnnpackPartitions(*interp), 0);
  }

  // Quasi-static input (DEQUANTIZE of static INT8 weight -> CAST F32->F16)
  // must not delegate the CAST node.
  {
    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<OperatorCode>> op_codes = {
        CreateOperatorCode(builder, BuiltinOperator_DEQUANTIZE),
        CreateOperatorCode(builder, BuiltinOperator_CAST),
    };
    const std::vector<uint8_t> weight_bytes = {1, 2, 3, 4};
    std::vector<flatbuffers::Offset<Buffer>> buffers = {
        CreateBuffer(builder, builder.CreateVector<uint8_t>({})),
        CreateBuffer(builder, builder.CreateVector(weight_bytes)),
    };
    auto quant = CreateQuantizationParameters(
        builder, 0, 0, builder.CreateVector<float>({0.5f}),
        builder.CreateVector<int64_t>({0}));
    auto shape = builder.CreateVector<int32_t>({4});
    std::vector<flatbuffers::Offset<Tensor>> tensors = {
        CreateTensor(builder, shape, TensorType_INT8, 1, 0, quant),
        CreateTensor(builder, shape, TensorType_FLOAT32, 0),
        CreateTensor(builder, shape, TensorType_FLOAT16, 0),
    };
    std::vector<flatbuffers::Offset<Operator>> ops = {
        CreateOperator(builder, 0, builder.CreateVector<int32_t>({0}),
                       builder.CreateVector<int32_t>({1})),
        CreateOperator(
            builder, 1, builder.CreateVector<int32_t>({1}),
            builder.CreateVector<int32_t>({2}), BuiltinOptions_CastOptions,
            CreateCastOptions(builder, TensorType_FLOAT32, TensorType_FLOAT16)
                .Union()),
    };
    auto sg = CreateSubGraph(builder, builder.CreateVector(tensors),
                             builder.CreateVector<int32_t>({}),
                             builder.CreateVector<int32_t>({2}),
                             builder.CreateVector(ops));
    auto model = FinishModel(builder, op_codes, {sg}, buffers);
    auto delegate = MakeXnnpackDelegate();
    auto interp = BuildInterpreter(model, resolver, delegate.get());
    ASSERT_NE(interp, nullptr);
    EXPECT_EQ(CountXnnpackPartitions(*interp), 0);
  }
}

std::vector<char> CreateCompositeDeadSubgraphModel(bool share_with_fallback,
                                                   bool share_leaf_with_if) {
  flatbuffers::FlatBufferBuilder builder;
  std::vector<flatbuffers::Offset<OperatorCode>> op_codes = {
      CreateOperatorCode(builder, BuiltinOperator_STABLEHLO_COMPOSITE),
      CreateOperatorCode(builder, BuiltinOperator_ABS),
      CreateOperatorCode(builder, BuiltinOperator_IF),
  };
  std::vector<flatbuffers::Offset<Buffer>> buffers = {
      CreateBuffer(builder, builder.CreateVector<uint8_t>({}))};

  flexbuffers::Builder valid_attr;
  valid_attr.Map([&]() { valid_attr.Int("gate_size", 4); });
  valid_attr.Finish();

  flexbuffers::Builder bad_attr;
  bad_attr.Map([&]() { bad_attr.Int("gate_size", 3); });
  bad_attr.Finish();

  // Subgraph 0: delegated 2-input odml.swiglu ([1, 4], [1, 4] -> [1, 4]) ->
  // subgraph 1.
  std::vector<flatbuffers::Offset<Tensor>> sg0_tensors = {
      CreateTensor(builder, builder.CreateVector<int32_t>({1, 4}),
                   TensorType_FLOAT32),
      CreateTensor(builder, builder.CreateVector<int32_t>({1, 4}),
                   TensorType_FLOAT32),
      CreateTensor(builder, builder.CreateVector<int32_t>({1, 4}),
                   TensorType_FLOAT32),
  };
  std::vector<int32_t> sg0_inputs = {0, 1};
  std::vector<int32_t> sg0_outputs = {2};
  std::vector<flatbuffers::Offset<Operator>> sg0_ops = {
      CreateOperator(builder, 0, builder.CreateVector<int32_t>({0, 1}),
                     builder.CreateVector<int32_t>({2}), BuiltinOptions_NONE, 0,
                     /*custom_options=*/0, CustomOptionsFormat_FLEXBUFFERS,
                     /*mutating_variable_inputs=*/0, /*intermediates=*/0,
                     /*large_custom_options_offset=*/0,
                     /*large_custom_options_size=*/0,
                     BuiltinOptions2_StableHLOCompositeOptions,
                     CreateStableHLOCompositeOptions(
                         builder, builder.CreateString("odml.swiglu"),
                         /*decomposition_subgraph_index=*/1,
                         builder.CreateVector(valid_attr.GetBuffer()))
                         .Union())};
  if (share_with_fallback) {
    sg0_tensors.push_back(CreateTensor(
        builder, builder.CreateVector<int32_t>({1, 4}), TensorType_FLOAT32));
    sg0_ops.push_back(
        CreateOperator(builder, 0, builder.CreateVector<int32_t>({0, 1}),
                       builder.CreateVector<int32_t>({3}), BuiltinOptions_NONE,
                       0, 0, CustomOptionsFormat_FLEXBUFFERS, 0, 0, 0, 0,
                       BuiltinOptions2_StableHLOCompositeOptions,
                       CreateStableHLOCompositeOptions(
                           builder, builder.CreateString("odml.swiglu"),
                           /*decomposition_subgraph_index=*/1,
                           builder.CreateVector(bad_attr.GetBuffer()))
                           .Union()));
    sg0_outputs.push_back(3);
  }
  if (share_leaf_with_if) {
    const int32_t cond_id = static_cast<int32_t>(sg0_tensors.size());
    sg0_tensors.push_back(CreateTensor(
        builder, builder.CreateVector<int32_t>({1}), TensorType_BOOL));
    const int32_t if_out_id = static_cast<int32_t>(sg0_tensors.size());
    sg0_tensors.push_back(CreateTensor(
        builder, builder.CreateVector<int32_t>({1, 4}), TensorType_FLOAT32));
    sg0_ops.push_back(CreateOperator(
        builder, 2, builder.CreateVector<int32_t>({cond_id, 0}),
        builder.CreateVector<int32_t>({if_out_id}), BuiltinOptions_IfOptions,
        CreateIfOptions(builder, /*then_subgraph_index=*/2,
                        /*else_subgraph_index=*/2)
            .Union()));
    sg0_inputs.push_back(cond_id);
    sg0_outputs.push_back(if_out_id);
  }
  auto sg0 = CreateSubGraph(builder, builder.CreateVector(sg0_tensors),
                            builder.CreateVector(sg0_inputs),
                            builder.CreateVector(sg0_outputs),
                            builder.CreateVector(sg0_ops));

  // Subgraph 1: decomposition subgraph referencing nested callee subgraph 2.
  std::vector<flatbuffers::Offset<Tensor>> sg1_tensors = {
      CreateTensor(builder, builder.CreateVector<int32_t>({1, 4}),
                   TensorType_FLOAT32),
      CreateTensor(builder, builder.CreateVector<int32_t>({1, 4}),
                   TensorType_FLOAT32),
      CreateTensor(builder, builder.CreateVector<int32_t>({1, 4}),
                   TensorType_FLOAT32),
  };
  flexbuffers::Builder empty_attr;
  empty_attr.Map([&]() {});
  empty_attr.Finish();
  std::vector<flatbuffers::Offset<Operator>> sg1_ops = {
      CreateOperator(builder, 0, builder.CreateVector<int32_t>({0}),
                     builder.CreateVector<int32_t>({2}), BuiltinOptions_NONE, 0,
                     0, CustomOptionsFormat_FLEXBUFFERS, 0, 0, 0, 0,
                     BuiltinOptions2_StableHLOCompositeOptions,
                     CreateStableHLOCompositeOptions(
                         builder, builder.CreateString("odml.sub"),
                         /*decomposition_subgraph_index=*/2,
                         builder.CreateVector(empty_attr.GetBuffer()))
                         .Union())};
  auto sg1 = CreateSubGraph(builder, builder.CreateVector(sg1_tensors),
                            builder.CreateVector<int32_t>({0, 1}),
                            builder.CreateVector<int32_t>({2}),
                            builder.CreateVector(sg1_ops));

  // Subgraph 2: nested leaf callee containing ABS ([1, 4] -> [1, 4]).
  std::vector<flatbuffers::Offset<Tensor>> sg2_tensors = {
      CreateTensor(builder, builder.CreateVector<int32_t>({1, 4}),
                   TensorType_FLOAT32),
      CreateTensor(builder, builder.CreateVector<int32_t>({1, 4}),
                   TensorType_FLOAT32),
  };
  std::vector<flatbuffers::Offset<Operator>> sg2_ops = {
      CreateOperator(builder, 1, builder.CreateVector<int32_t>({0}),
                     builder.CreateVector<int32_t>({1}))};
  auto sg2 = CreateSubGraph(builder, builder.CreateVector(sg2_tensors),
                            builder.CreateVector<int32_t>({0}),
                            builder.CreateVector<int32_t>({1}),
                            builder.CreateVector(sg2_ops));

  return FinishModel(builder, op_codes, {sg0, sg1, sg2}, buffers);
}

TEST(CastAndDeadSubgraphTest, MarksDeadCompositeSubgraphTreeSkippable) {
  ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  auto model = CreateCompositeDeadSubgraphModel(
      /*share_with_fallback=*/false, /*share_leaf_with_if=*/false);
  auto delegate = MakeXnnpackDelegate();
  auto interp = BuildInterpreter(model, resolver, delegate.get());
  ASSERT_NE(interp, nullptr);
  EXPECT_TRUE(IsFullyDelegated(*interp, /*subgraph_idx=*/0));
  EXPECT_FALSE(interp->subgraph(0)->IsDelegationSkippable());
  EXPECT_TRUE(interp->subgraph(1)->IsDelegationSkippable());
  EXPECT_TRUE(interp->subgraph(2)->IsDelegationSkippable());
  EXPECT_EQ(CountXnnpackPartitions(*interp, /*subgraph_idx=*/2), 0);

  // Verify the delegated composite executes accurately.
  const std::vector<float> gate = {-1.0f, 0.0f, 1.0f, 2.0f};
  const std::vector<float> up = {2.0f, 3.0f, 4.0f, 5.0f};
  std::memcpy(interp->typed_input_tensor<float>(0), gate.data(),
              gate.size() * sizeof(float));
  std::memcpy(interp->typed_input_tensor<float>(1), up.data(),
              up.size() * sizeof(float));
  ASSERT_EQ(interp->Invoke(), kTfLiteOk);
  const float* out = interp->typed_output_tensor<float>(0);
  for (int i = 0; i < 4; ++i) {
    const float expected = (gate[i] / (1.0f + std::exp(-gate[i]))) * up[i];
    EXPECT_NEAR(out[i], expected, 1e-4f);
  }
}

TEST(CastAndDeadSubgraphTest, KeepsSharedCompositeSubgraphDelegable) {
  ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  auto model = CreateCompositeDeadSubgraphModel(
      /*share_with_fallback=*/true, /*share_leaf_with_if=*/false);
  auto delegate = MakeXnnpackDelegate();
  auto interp = BuildInterpreter(model, resolver, delegate.get());
  ASSERT_NE(interp, nullptr);
  EXPECT_EQ(CountXnnpackPartitions(*interp, /*subgraph_idx=*/0), 1);
  EXPECT_FALSE(interp->subgraph(1)->IsDelegationSkippable());
  EXPECT_FALSE(interp->subgraph(2)->IsDelegationSkippable());
  EXPECT_EQ(CountXnnpackPartitions(*interp, /*subgraph_idx=*/2), 1);
}

TEST(CastAndDeadSubgraphTest, KeepsLeafSubgraphReferencedByIfDelegable) {
  ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  auto model = CreateCompositeDeadSubgraphModel(
      /*share_with_fallback=*/false, /*share_leaf_with_if=*/true);
  auto delegate = MakeXnnpackDelegate();
  auto interp = BuildInterpreter(model, resolver, delegate.get());
  ASSERT_NE(interp, nullptr);
  EXPECT_EQ(CountXnnpackPartitions(*interp, /*subgraph_idx=*/0), 1);
  EXPECT_TRUE(interp->subgraph(1)->IsDelegationSkippable());
  EXPECT_FALSE(interp->subgraph(2)->IsDelegationSkippable());
  EXPECT_EQ(CountXnnpackPartitions(*interp, /*subgraph_idx=*/2), 1);
}

TfLiteStatus NoOpPrepare(TfLiteContext*, TfLiteNode*) { return kTfLiteOk; }
TfLiteStatus NoOpEval(TfLiteContext*, TfLiteNode*) { return kTfLiteOk; }

const TfLiteRegistration* GetNoOpRegistration() {
  static TfLiteRegistration reg = {
      /*init=*/nullptr,
      /*free=*/nullptr,
      /*prepare=*/NoOpPrepare,
      /*invoke=*/NoOpEval,
  };
  return &reg;
}

TEST(CastAndDeadSubgraphTest,
     KeepsLeafSubgraphsReferencedByControlFlowOpsDelegable) {
  ops::builtin::BuiltinOpResolverWithoutDefaultDelegates base_resolver;
  MutableOpResolver resolver;
  resolver.AddAll(base_resolver);
  resolver.AddBuiltin(BuiltinOperator_WHILE, GetNoOpRegistration());
  resolver.AddBuiltin(BuiltinOperator_CALL_ONCE, GetNoOpRegistration());
  resolver.AddBuiltin(BuiltinOperator_STABLEHLO_CASE, GetNoOpRegistration());
  resolver.AddBuiltin(BuiltinOperator_STABLEHLO_REDUCE_WINDOW,
                      GetNoOpRegistration());
  resolver.AddBuiltin(BuiltinOperator_STABLEHLO_SCATTER, GetNoOpRegistration());

  flatbuffers::FlatBufferBuilder builder;
  std::vector<flatbuffers::Offset<OperatorCode>> op_codes = {
      CreateOperatorCode(builder, BuiltinOperator_STABLEHLO_COMPOSITE),  // 0
      CreateOperatorCode(builder, BuiltinOperator_ABS),                  // 1
      CreateOperatorCode(builder, BuiltinOperator_WHILE),                // 2
      CreateOperatorCode(builder, BuiltinOperator_CALL_ONCE),            // 3
      CreateOperatorCode(builder, BuiltinOperator_STABLEHLO_CASE),       // 4
      CreateOperatorCode(builder,
                         BuiltinOperator_STABLEHLO_REDUCE_WINDOW),     // 5
      CreateOperatorCode(builder, BuiltinOperator_STABLEHLO_SCATTER),  // 6
  };
  std::vector<flatbuffers::Offset<Buffer>> buffers = {
      CreateBuffer(builder, builder.CreateVector<uint8_t>({})),
  };
  flexbuffers::Builder valid_attr;
  valid_attr.Map([&]() { valid_attr.Int("gate_size", 4); });
  valid_attr.Finish();
  flexbuffers::Builder empty_attr;
  empty_attr.Map([&]() {});
  empty_attr.Finish();

  auto make_composite =
      [&](const char* name, int32_t sg_idx, const std::vector<int32_t>& ins,
          const std::vector<int32_t>& outs, const flexbuffers::Builder& attr) {
        return CreateOperator(builder, 0, builder.CreateVector(ins),
                              builder.CreateVector(outs), BuiltinOptions_NONE,
                              0, 0, CustomOptionsFormat_FLEXBUFFERS, 0, 0, 0, 0,
                              BuiltinOptions2_StableHLOCompositeOptions,
                              CreateStableHLOCompositeOptions(
                                  builder, builder.CreateString(name), sg_idx,
                                  builder.CreateVector(attr.GetBuffer()))
                                  .Union());
      };

  // Subgraph 0: delegated odml.swiglu -> sg1, plus active control-flow callers
  // keeping sg2..sg7 live while leaving sg1 and sg8 dead.
  std::vector<flatbuffers::Offset<Tensor>> sg0_tensors;
  for (int i = 0; i < 8; ++i) {
    sg0_tensors.push_back(CreateTensor(
        builder, builder.CreateVector<int32_t>({1, 4}), TensorType_FLOAT32));
  }
  std::vector<flatbuffers::Offset<Operator>> sg0_ops = {
      make_composite("odml.swiglu", 1, {0, 1}, {2}, valid_attr),
      CreateOperator(
          builder, 2, builder.CreateVector<int32_t>({0}),
          builder.CreateVector<int32_t>({3}), BuiltinOptions_WhileOptions,
          CreateWhileOptions(builder, /*cond=*/2, /*body=*/3).Union()),
      CreateOperator(builder, 3, builder.CreateVector<int32_t>({}),
                     builder.CreateVector<int32_t>({}),
                     BuiltinOptions_CallOnceOptions,
                     CreateCallOnceOptions(builder, /*init=*/4).Union()),
      CreateOperator(builder, 4, builder.CreateVector<int32_t>({0}),
                     builder.CreateVector<int32_t>({4}), BuiltinOptions_NONE, 0,
                     0, CustomOptionsFormat_FLEXBUFFERS, 0, 0, 0, 0,
                     BuiltinOptions2_StablehloCaseOptions,
                     CreateStablehloCaseOptions(
                         builder, builder.CreateVector<int32_t>({5}))
                         .Union()),
      CreateOperator(
          builder, 5, builder.CreateVector<int32_t>({0}),
          builder.CreateVector<int32_t>({5}), BuiltinOptions_NONE, 0, 0,
          CustomOptionsFormat_FLEXBUFFERS, 0, 0, 0, 0,
          BuiltinOptions2_StablehloReduceWindowOptions,
          CreateStablehloReduceWindowOptions(
              builder,
              /*window_dimensions=*/builder.CreateVector<int64_t>({1, 1}),
              /*window_strides=*/0, /*base_dilations=*/0,
              /*window_dilations=*/0, /*padding=*/0,
              /*body_subgraph_index=*/6)
              .Union()),
      CreateOperator(
          builder, 6, builder.CreateVector<int32_t>({0}),
          builder.CreateVector<int32_t>({6}), BuiltinOptions_NONE, 0, 0,
          CustomOptionsFormat_FLEXBUFFERS, 0, 0, 0, 0,
          BuiltinOptions2_StablehloScatterOptions,
          CreateStablehloScatterOptions(
              builder, /*indices_are_sorted=*/false,
              /*update_window_dims=*/0, /*inserted_window_dims=*/0,
              /*scatter_dims_to_operand_dims=*/0, /*index_vector_dim=*/0,
              /*unique_indices=*/false,
              /*update_computation_subgraph_index=*/7)
              .Union()),
  };
  auto sg0 = CreateSubGraph(builder, builder.CreateVector(sg0_tensors),
                            builder.CreateVector<int32_t>({0, 1}),
                            builder.CreateVector<int32_t>({2, 3, 4, 5, 6}),
                            builder.CreateVector(sg0_ops));

  // Subgraph 1: dead decomposition referencing sg2..sg8 (with duplicate sg8).
  std::vector<flatbuffers::Offset<Tensor>> sg1_tensors = {
      CreateTensor(builder, builder.CreateVector<int32_t>({1, 4}),
                   TensorType_FLOAT32),
      CreateTensor(builder, builder.CreateVector<int32_t>({1, 4}),
                   TensorType_FLOAT32),
  };
  std::vector<flatbuffers::Offset<Operator>> sg1_ops;
  for (int leaf = 2; leaf <= 8; ++leaf) {
    const int32_t out_id = static_cast<int32_t>(sg1_tensors.size());
    sg1_tensors.push_back(CreateTensor(
        builder, builder.CreateVector<int32_t>({1, 4}), TensorType_FLOAT32));
    sg1_ops.push_back(
        make_composite("odml.sub", leaf, {0}, {out_id}, empty_attr));
  }
  // Duplicate reference to sg8 exercises the already-visited candidate branch.
  const int32_t dup_out = static_cast<int32_t>(sg1_tensors.size());
  sg1_tensors.push_back(CreateTensor(
      builder, builder.CreateVector<int32_t>({1, 4}), TensorType_FLOAT32));
  sg1_ops.push_back(make_composite("odml.sub", 8, {0}, {dup_out}, empty_attr));
  auto sg1 = CreateSubGraph(builder, builder.CreateVector(sg1_tensors),
                            builder.CreateVector<int32_t>({0, 1}),
                            builder.CreateVector<int32_t>({dup_out}),
                            builder.CreateVector(sg1_ops));

  std::vector<flatbuffers::Offset<SubGraph>> subgraphs = {sg0, sg1};
  for (int leaf = 2; leaf <= 8; ++leaf) {
    std::vector<flatbuffers::Offset<Tensor>> lt = {
        CreateTensor(builder, builder.CreateVector<int32_t>({1, 4}),
                     TensorType_FLOAT32),
        CreateTensor(builder, builder.CreateVector<int32_t>({1, 4}),
                     TensorType_FLOAT32),
    };
    std::vector<flatbuffers::Offset<Operator>> lo = {
        CreateOperator(builder, 1, builder.CreateVector<int32_t>({0}),
                       builder.CreateVector<int32_t>({1}))};
    subgraphs.push_back(CreateSubGraph(
        builder, builder.CreateVector(lt), builder.CreateVector<int32_t>({0}),
        builder.CreateVector<int32_t>({1}), builder.CreateVector(lo)));
  }

  auto model = FinishModel(builder, op_codes, subgraphs, buffers);
  auto delegate = MakeXnnpackDelegate();
  auto interp = BuildInterpreter(model, resolver, delegate.get());
  ASSERT_NE(interp, nullptr);
  EXPECT_TRUE(interp->subgraph(1)->IsDelegationSkippable());
  for (int leaf = 2; leaf <= 7; ++leaf) {
    EXPECT_FALSE(interp->subgraph(leaf)->IsDelegationSkippable())
        << "leaf subgraph " << leaf << " should remain delegable";
    EXPECT_EQ(CountXnnpackPartitions(*interp, leaf), 1)
        << "leaf subgraph " << leaf << " should be delegated";
  }
  EXPECT_TRUE(interp->subgraph(8)->IsDelegationSkippable());
  EXPECT_EQ(CountXnnpackPartitions(*interp, 8), 0);
}

TEST(CastAndDeadSubgraphTest, HandlesSingleSubgraphAndPreDelegatedCallee) {
  ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  flexbuffers::Builder valid_attr;
  valid_attr.Map([&]() { valid_attr.Int("gate_size", 4); });
  valid_attr.Finish();

  // Single-subgraph model with a delegated odml.swiglu pointing to an
  // out-of-range subgraph_index exercises the num_subgraphs <= 1 early return.
  {
    flatbuffers::FlatBufferBuilder builder;
    auto op_codes = std::vector<flatbuffers::Offset<OperatorCode>>{
        CreateOperatorCode(builder, BuiltinOperator_STABLEHLO_COMPOSITE)};
    auto buffers = std::vector<flatbuffers::Offset<Buffer>>{
        CreateBuffer(builder, builder.CreateVector<uint8_t>({}))};
    auto tensors = std::vector<flatbuffers::Offset<Tensor>>{
        CreateTensor(builder, builder.CreateVector<int32_t>({1, 4}),
                     TensorType_FLOAT32),
        CreateTensor(builder, builder.CreateVector<int32_t>({1, 4}),
                     TensorType_FLOAT32),
        CreateTensor(builder, builder.CreateVector<int32_t>({1, 4}),
                     TensorType_FLOAT32),
    };
    auto ops = std::vector<flatbuffers::Offset<Operator>>{
        CreateOperator(builder, 0, builder.CreateVector<int32_t>({0, 1}),
                       builder.CreateVector<int32_t>({2}), BuiltinOptions_NONE,
                       0, 0, CustomOptionsFormat_FLEXBUFFERS, 0, 0, 0, 0,
                       BuiltinOptions2_StableHLOCompositeOptions,
                       CreateStableHLOCompositeOptions(
                           builder, builder.CreateString("odml.swiglu"),
                           /*decomposition_subgraph_index=*/1,
                           builder.CreateVector(valid_attr.GetBuffer()))
                           .Union())};
    auto sg0 = CreateSubGraph(builder, builder.CreateVector(tensors),
                              builder.CreateVector<int32_t>({0, 1}),
                              builder.CreateVector<int32_t>({2}),
                              builder.CreateVector(ops));
    auto model = FinishModel(builder, op_codes, {sg0}, buffers);
    auto delegate = MakeXnnpackDelegate();
    auto interp = BuildInterpreter(model, resolver, delegate.get());
    ASSERT_NE(interp, nullptr);
    EXPECT_TRUE(IsFullyDelegated(*interp, /*subgraph_idx=*/0));
  }

  // Reverse-ordered callee: sg1 is delegated before sg3, so when sg3 delegates
  // a composite backed by sg1, MarkDeadCompositeSubgraphsSkippable traverses
  // sg1's pre_delegation_execution_plan() and marks both sg1 and sg2 skippable.
  {
    flatbuffers::FlatBufferBuilder builder;
    auto op_codes = std::vector<flatbuffers::Offset<OperatorCode>>{
        CreateOperatorCode(builder, BuiltinOperator_STABLEHLO_COMPOSITE),
        CreateOperatorCode(builder, BuiltinOperator_ABS),
    };
    auto buffers = std::vector<flatbuffers::Offset<Buffer>>{
        CreateBuffer(builder, builder.CreateVector<uint8_t>({}))};
    auto make_swiglu_sg = [&](int32_t callee) {
      auto t = std::vector<flatbuffers::Offset<Tensor>>{
          CreateTensor(builder, builder.CreateVector<int32_t>({1, 4}),
                       TensorType_FLOAT32),
          CreateTensor(builder, builder.CreateVector<int32_t>({1, 4}),
                       TensorType_FLOAT32),
          CreateTensor(builder, builder.CreateVector<int32_t>({1, 4}),
                       TensorType_FLOAT32),
      };
      auto o = std::vector<flatbuffers::Offset<Operator>>{CreateOperator(
          builder, 0, builder.CreateVector<int32_t>({0, 1}),
          builder.CreateVector<int32_t>({2}), BuiltinOptions_NONE, 0, 0,
          CustomOptionsFormat_FLEXBUFFERS, 0, 0, 0, 0,
          BuiltinOptions2_StableHLOCompositeOptions,
          CreateStableHLOCompositeOptions(
              builder, builder.CreateString("odml.swiglu"), callee,
              builder.CreateVector(valid_attr.GetBuffer()))
              .Union())};
      return CreateSubGraph(builder, builder.CreateVector(t),
                            builder.CreateVector<int32_t>({0, 1}),
                            builder.CreateVector<int32_t>({2}),
                            builder.CreateVector(o));
    };
    auto make_abs_sg = [&]() {
      auto t = std::vector<flatbuffers::Offset<Tensor>>{
          CreateTensor(builder, builder.CreateVector<int32_t>({1, 4}),
                       TensorType_FLOAT32),
          CreateTensor(builder, builder.CreateVector<int32_t>({1, 4}),
                       TensorType_FLOAT32),
      };
      auto o = std::vector<flatbuffers::Offset<Operator>>{
          CreateOperator(builder, 1, builder.CreateVector<int32_t>({0}),
                         builder.CreateVector<int32_t>({1}))};
      return CreateSubGraph(
          builder, builder.CreateVector(t), builder.CreateVector<int32_t>({0}),
          builder.CreateVector<int32_t>({1}), builder.CreateVector(o));
    };
    // sg0: simple ABS, sg1: odml.swiglu -> sg2, sg2: ABS, sg3: odml.swiglu ->
    // sg1.
    auto model = FinishModel(
        builder, op_codes,
        {make_abs_sg(), make_swiglu_sg(2), make_abs_sg(), make_swiglu_sg(1)},
        buffers);
    auto delegate = MakeXnnpackDelegate();
    auto interp = BuildInterpreter(model, resolver, delegate.get());
    ASSERT_NE(interp, nullptr);
    EXPECT_TRUE(interp->subgraph(1)->IsDelegationSkippable());
    EXPECT_TRUE(interp->subgraph(2)->IsDelegationSkippable());
    EXPECT_FALSE(interp->subgraph(3)->IsDelegationSkippable());
  }
}

}  // namespace
}  // namespace xnnpack
}  // namespace tflite
