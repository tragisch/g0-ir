# Error inventory

The table covers the public error enums in the G0-IR crate, including backend interfaces and corpus tooling. Plugin-specific diagnostics and CLI text are outside this scope. Each row describes a failure stage, trigger and diagnostic content. The named test checks the variant directly or through a shared assertion. Wording may vary. Exceptions identify internal guards and reserved variants. See the [diagnostic contracts](diagnostics.md) for cross-stage assertions.

## Graph construction (GraphError)

[Declaration](../../crates/g0-ir/src/graph/mod.rs)

| Variant | Trigger and diagnostic | Test or exception |
| --- | --- | --- |
| `UnknownValue` | Unknown operand ID | [`unknown_builder_input_leaves_graph_unchanged`](../../crates/g0-ir/tests/spec_conformance.rs) |
| `InvalidMatMulShape` | Inner dimensions disagree, report both shapes | [`shape_errors_preserve_operands_and_graph_context`](../../crates/g0-ir/tests/simple_graphs.rs) |
| `InvalidReshape` | Changed element count, report source and target | [`shape_errors_preserve_operands_and_graph_context`](../../crates/g0-ir/tests/simple_graphs.rs) |
| `InvalidBroadcast` | Incompatible trailing dimensions, report both shapes | [`opset2_builders_validate_and_roundtrip_static_contracts`](../../crates/g0-ir/tests/simple_graphs.rs) |
| `InvalidTransposePermutation` | Repeated axis, report rank and permutation | [`shape_errors_preserve_operands_and_graph_context`](../../crates/g0-ir/tests/simple_graphs.rs) |
| `InvalidConstantData` | Payload count differs, report actual and expected | [`version_2_requires_data_fields_and_validates_constant_payload_lengths`](../../crates/g0-ir/tests/simple_graphs.rs) |
| `InvalidAttribute` | Empty reduction axes, identify operation and field | [`opset2_builders_reject_empty_reduction_axes_and_mismatched_matmul_dtypes`](../../crates/g0-ir/tests/simple_graphs.rs) |
| `InvalidOperationShape` | MatMul operand types differ, identify operation and reason | [`opset2_builders_reject_empty_reduction_axes_and_mismatched_matmul_dtypes`](../../crates/g0-ir/tests/simple_graphs.rs) |
| `Validation` | Invalid state depth, preserve the validation cause | [`builder_records_depth_and_rejects_zero`](../../crates/g0-ir/tests/state.rs) |

## Graph structure, tensor metadata and executable profile (ValidationError)

[Declaration](../../crates/g0-ir/src/validation/mod.rs)

| Variant | Trigger and diagnostic | Test or exception |
| --- | --- | --- |
| `InvalidGraphReference` | Out-of-bounds ID, report field and index | [`edited_graph_checks_references_ownership_and_cycles`](../../crates/g0-ir/tests/spec_conformance.rs) |
| `UnknownInput` | Unknown operand, identify node and value | [`edited_graph_checks_references_ownership_and_cycles`](../../crates/g0-ir/tests/spec_conformance.rs) |
| `UnknownOutput` | Unknown result, identify node and value | [`edited_graph_checks_references_ownership_and_cycles`](../../crates/g0-ir/tests/spec_conformance.rs) |
| `MissingProducer` | Value lacks its owning producer | [`edited_graph_checks_references_ownership_and_cycles`](../../crates/g0-ir/tests/spec_conformance.rs) |
| `UnsupportedOpsetVersion` | Graph version outside the supported range | [`structural_failures_identify_the_bad_node`](../../crates/g0-ir/tests/spec_conformance.rs) |
| `Cycle` | Graph contains a dependency cycle | [`edited_graph_checks_references_ownership_and_cycles`](../../crates/g0-ir/tests/spec_conformance.rs) |
| `WrongInputCount` | Operand arity outside operation range | [`contract_add`](../../crates/g0-ir/tests/conformance_corpus.rs) |
| `WrongOutputCount` | Result count differs from one | [`contract_add`](../../crates/g0-ir/tests/conformance_corpus.rs) |
| `DTypeMismatch` | Operand or result type differs from contract | [`reduce_min_and_argmax`](../../crates/g0-ir/tests/opset5.rs) |
| `ShapeMismatch` | Expected and declared shapes differ | [`validation_rejects_invalid_matmul_output_shape`](../../crates/g0-ir/tests/simple_graphs.rs) |
| `InvalidBroadcast` | Operands cannot broadcast, report node and both shapes | [`shape_errors_preserve_operands_and_graph_context`](../../crates/g0-ir/tests/simple_graphs.rs) |
| `InvalidMatMul` | Matrix dimensions incompatible, report both shapes | [`executes_batched_matmul_with_broadcast_batch`](../../crates/g0-ir/tests/opset2_executor.rs) |
| `InvalidReshape` | Element count changes, report both shapes | [`validation_rejects_invalid_reshape_element_count`](../../crates/g0-ir/tests/simple_graphs.rs) |
| `MissingAttribute` | Required field absent, identify node and field | [`validation_rejects_reshape_missing_or_invalid_shape_attribute`](../../crates/g0-ir/tests/simple_graphs.rs) |
| `InvalidAttribute` | Wrong field type or domain, identify node and field | [`oversized_windows_fail_before_shape_subtraction`](../../crates/g0-ir/tests/opset2_executor.rs) |
| `InvalidSoftmaxAxis` | Axis outside rank, report both | [`validation_rejects_softmax_axis_out_of_range`](../../crates/g0-ir/tests/simple_graphs.rs) |
| `TensorSizeOverflow` | Unrepresentable tensor storage or strides in graph validation and Rust emission | [`rust_emission_rejects_overflow_before_optimization`](../../crates/g0-ir/tests/rust_emitter_opset2.rs) |
| `InvalidConstantDataType` | Inline payload type differs from tensor type | [`validation_keeps_float64_data_and_dtype_together`](../../crates/g0-ir/tests/float64.rs) |
| `InvalidConstantDataLength` | Inline count differs from shape | [`inline_payloads_match_their_constant`](../../crates/g0-ir/tests/spec_conformance.rs) |
| `InvalidExternalPackageReference` | Empty external package reference, identify value | [`external_descriptor_is_checked_without_io`](../../crates/g0-ir/tests/spec_conformance.rs) |
| `InvalidExternalElementCount` | External element count differs from shape | [`external_descriptor_is_checked_without_io`](../../crates/g0-ir/tests/spec_conformance.rs) |
| `InvalidExternalDataLength` | External byte count differs from storage size | [`external_weights_require_matching_shape_size_and_storage_dtype`](../../crates/g0-ir/tests/simple_graphs.rs) |
| `InvalidExternalStorageDType` | Storage type disagrees with tensor or quantizer | [`validation_keeps_float64_data_and_dtype_together`](../../crates/g0-ir/tests/float64.rs) |
| `ExternalWeightResolution` | Resolver fails, report value ID and cause | [`resolver_errors_and_unsupported_storage_are_reported`](../../crates/g0-ir/tests/external_weights_backends.rs) |
| `NonFiniteConstantData` | Inline floating point value is NaN or infinite | [`validation_keeps_float64_data_and_dtype_together`](../../crates/g0-ir/tests/float64.rs) |
| `ConstantDataOnNonConstant` | Payload attached to a nonconstant | [`inline_payloads_match_their_constant`](../../crates/g0-ir/tests/spec_conformance.rs) |
| `MissingConstantData` | Executable constant has no usable data | [`validates_serializes_and_visualizes_mlp_graph`](../../crates/g0-ir/tests/simple_graphs.rs) |
| `UnsupportedExecutableDType` | Unsupported executable value type, e.g. float16 | [`executable_checks_follow_structural_validation`](../../crates/g0-ir/tests/simple_graphs.rs) |
| `UnsupportedExecutableQuantization` | Quantization outside the executable weight profile | [`executable_checks_follow_structural_validation`](../../crates/g0-ir/tests/simple_graphs.rs) |
| `UnsupportedExecutableOperation` | Operation outside the executable profile | Exception. Reserved variant with no current producer |
| `UnsupportedExecutableSoftmaxAxis` | Noninteger Softmax axis | Exception. Attribute validation rejects this before executable checks |
| `ExecutableRequiresSingleOutput` | No graph outputs, require at least one despite the legacy variant name | [`executable_checks_follow_structural_validation`](../../crates/g0-ir/tests/simple_graphs.rs) |
| `QuantizedConstantDataUnsupported` | Inline payload with quantization | [`executable_checks_follow_structural_validation`](../../crates/g0-ir/tests/simple_graphs.rs) |
| `InvalidQuantizationDType` | Linear quantization on float64, report value and dtype | [`validation_rejects_invalid_structured_quantization_parameters`](../../crates/g0-ir/tests/simple_graphs.rs) |
| `InvalidQuantizationScale` | Nonpositive or nonfinite scale | [`validation_rejects_invalid_structured_quantization_parameters`](../../crates/g0-ir/tests/simple_graphs.rs) |
| `InvalidQuantizationAxis` | Quantization axis outside tensor rank | [`validation_rejects_invalid_structured_quantization_parameters`](../../crates/g0-ir/tests/simple_graphs.rs) |
| `InvalidQuantizationBlockSize` | Invalid block size | [`validation_rejects_invalid_structured_quantization_parameters`](../../crates/g0-ir/tests/simple_graphs.rs) |
| `InvalidQuantizationParameterCount` | Wrong parameter count, report parameter and both counts | [`validation_rejects_invalid_structured_quantization_parameters`](../../crates/g0-ir/tests/simple_graphs.rs) |
| `InvalidQuantizationZeroPoint` | Zero point outside storage range or scheme | [`validation_rejects_invalid_structured_quantization_parameters`](../../crates/g0-ir/tests/simple_graphs.rs) |
| `InvalidState` | Invalid step pairing or depth, report reason | [`validation_rejects_malformed_pairs`](../../crates/g0-ir/tests/state.rs) |

## Graph JSON decoding (JsonError)

[Declaration](../../crates/g0-ir/src/serialization/json.rs)

| Variant | Trigger and diagnostic | Test or exception |
| --- | --- | --- |
| `Parse` | Malformed syntax, report byte offset and reason | [`json_reader_rejects_malformed_json_fixture`](../../crates/g0-ir/tests/simple_graphs.rs) |
| `Schema` | Unknown operation or dtype, report field error | [`json_reader_rejects_unknown_operation_and_dtype`](../../crates/g0-ir/tests/simple_graphs.rs) |
| `UnsupportedVersion` | Unsupported document version | [`json_reader_rejects_unsupported_format_version`](../../crates/g0-ir/tests/simple_graphs.rs) |
| `UnsupportedOpsetVersion` | Unsupported operation set version | [`json_format_and_opset_versions_are_independent`](../../crates/g0-ir/tests/simple_graphs.rs) |
| `RuntimeModel` | Runtime envelope passed to a static JSON reader, require runtime-aware execution or specialization | [`runtime_cli_checks_specializes_runs_and_rejects_static_backend`](../../crates/g0-ir/tests/runtime_shapes.rs) |
| `UnsupportedOperationForOpset` | Operation introduced later, report name and declared version | [`opset1_json_rejects_opset2_operation`](../../crates/g0-ir/tests/simple_graphs.rs) |

## Weight package creation and inspection (WeightPackageError)

[Declaration](../../crates/g0-ir/src/weights.rs)

| Variant | Trigger and diagnostic | Test or exception |
| --- | --- | --- |
| `Io` | Write to absent parent, retain I/O kind | [`resolver_requires_a_matching_file_and_entry`](../../crates/g0-ir/tests/weight_package_checksum.rs) |
| `InvalidPackage` | Corrupt package, identify invalid field or checksum | [`rejects_truncated_packages_and_invalid_fields`](../../crates/g0-ir/tests/weight_package_checksum.rs) |
| `InvalidEntry` | Wrong blob size, identify entry and expected length | [`rejects_truncated_packages_and_invalid_fields`](../../crates/g0-ir/tests/weight_package_checksum.rs) |
| `DuplicateEntry` | Name already present, report name | [`empty_packages_and_odd_packed_entries_roundtrip`](../../crates/g0-ir/tests/weight_package_checksum.rs) |

## Optimization (OptimizeError)

[Declaration](../../crates/g0-ir/src/optimizer/mod.rs)

| Variant | Trigger and diagnostic | Test or exception |
| --- | --- | --- |
| `Validation` | Input graph fails validation, preserve cause | [`optimization_does_not_mutate_its_input_and_is_idempotent`](../../crates/g0-ir/tests/optimizer.rs) |
| `Graph` | Graph builder fails during reconstruction | Exception. Rebuild uses validated operands and shapes. A failure would indicate an optimizer defect |
| `MissingMappedValue` | No replacement for an old ID | Exception. Private remapping invariant after dependency ordering |

## Backend profile decoding (ProfileError)

[Declaration](../../crates/g0-ir/src/backends/capabilities.rs)

| Variant | Trigger and diagnostic | Test or exception |
| --- | --- | --- |
| `Json` | Malformed profile fields, preserve JSON cause | [`malformed_profiles_reject_invalid_contract_fields`](../../crates/g0-ir/tests/backend_contract.rs) |
| `WrongBackend` | Profile names another backend | [`capabilities_round_trip_through_their_profile_json`](../../crates/g0-ir/tests/backend_contract.rs) |
| `UnknownOperation` | Unrecognized operation name | [`profiles_without_the_newer_keys_keep_their_old_meaning`](../../crates/g0-ir/tests/backend_contract.rs) |
| `UnknownDType` | Unrecognized dtype name | [`malformed_profiles_reject_invalid_contract_fields`](../../crates/g0-ir/tests/backend_contract.rs) |
| `UnknownRule` | Unknown limit rule | [`malformed_profiles_reject_invalid_contract_fields`](../../crates/g0-ir/tests/backend_contract.rs) |
| `UnknownVersion` | Unsupported profile version | [`malformed_profiles_reject_invalid_contract_fields`](../../crates/g0-ir/tests/backend_contract.rs) |

## Capability checking and emission (BackendError)

[Declaration](../../crates/g0-ir/src/backends/mod.rs)

| Variant | Trigger and diagnostic | Test or exception |
| --- | --- | --- |
| `Validation` | Invalid graph, preserve validation error | [`check_reports_each_capability_in_a_fixed_order`](../../crates/g0-ir/tests/backend_contract.rs) |
| `Optimization` | Simulated optimizer failure, preserve error in corpus rejection | [`emission_distinguishes_backend_limits_from_invalid_rejections`](../../crates/g0-ir/tests/conformance_corpus.rs) |
| `UnsupportedOpsetVersion` | Opset outside backend range | [`check_reports_each_capability_in_a_fixed_order`](../../crates/g0-ir/tests/backend_contract.rs) |
| `RequiresSingleOutput` | Single-output backend receives a different count | [`check_reports_each_capability_in_a_fixed_order`](../../crates/g0-ir/tests/backend_contract.rs) |
| `UnsupportedOperation` | Operation absent from backend capabilities | [`capabilities_reject_unsupported_runtime_operations`](../../crates/g0-ir/tests/execution_plan.rs) |
| `UnsupportedDType` | Tensor type absent from capabilities | [`check_reports_each_capability_in_a_fixed_order`](../../crates/g0-ir/tests/backend_contract.rs) |
| `UnsupportedQuantization` | Quantized value with no backend support | [`rejects_quantization_and_external_weights_without_capabilities`](../../crates/g0-ir/tests/execution_plan.rs) |
| `UnsupportedExternalWeights` | External storage unsupported by backend | [`rejects_quantization_and_external_weights_without_capabilities`](../../crates/g0-ir/tests/execution_plan.rs) |
| `MissingConstantData` | Backend needs inline data for a constant | [`check_reports_each_capability_in_a_fixed_order`](../../crates/g0-ir/tests/backend_contract.rs) |
| `UnsupportedSoftmaxAxis` | Softmax axis outside backend support | Exception. Reserved variant. Axis restrictions use ProfileViolation |
| `ProfileViolation` | Operation violates a profile limit, report node and rule | [`profile_accepts_conv2d_with_and_without_bias_but_not_dilated`](../../crates/g0-ir/tests/execution_plan.rs) |
| `ExternalWeightResolution` | Resolved byte length invalid, report backend, value and length | [`resolves_external_float32_constants_at_execution_time`](../../crates/g0-ir/tests/runtime_executor.rs) |
| `Other` | Memory budget overflow, identify backend and reason | [`memory_plan_checks_constant_and_temporary_sums`](../../crates/g0-ir/tests/execution_plan.rs) |

## Reference compilation, binding and execution (ExecutorError)

[Declaration](../../crates/g0-ir/src/runtime/mod.rs)

| Variant | Trigger and diagnostic | Test or exception |
| --- | --- | --- |
| `Validation` | Invalid graph, preserve validation error | [`shape_errors_preserve_operands_and_graph_context`](../../crates/g0-ir/tests/simple_graphs.rs) |
| `UnsupportedOperation` | Unexpected dispatch operation | Exception. Input and Constant are bound separately. The private dispatcher only receives supported kernels |
| `UnsupportedDType` | Operand dtype outside reference profile | [`rejects_float_arithmetic_on_integer_values`](../../crates/g0-ir/tests/opset2_executor.rs) |
| `UnsupportedQuantization` | Unsupported quantized tensor | [`construction_rejects_non_executable_graphs`](../../crates/g0-ir/tests/runtime_executor.rs) |
| `RequiresSingleOutput` | Single-output call on multiple outputs | [`executes_multi_output_graphs_and_emits_valid_rust`](../../crates/g0-ir/tests/runtime_executor.rs) |
| `MissingConstantData` | No data for required constant | [`construction_rejects_non_executable_graphs`](../../crates/g0-ir/tests/runtime_executor.rs) |
| `ExternalResolverRequired` | External constant without resolver | [`resolves_external_float32_constants_at_execution_time`](../../crates/g0-ir/tests/runtime_executor.rs) |
| `ExternalWeightResolution` | Resolver cannot read package | [`resolves_external_float32_constants_at_execution_time`](../../crates/g0-ir/tests/runtime_executor.rs) |
| `InvalidExternalData` | Resolver returned too few bytes | [`resolves_external_float32_constants_at_execution_time`](../../crates/g0-ir/tests/runtime_executor.rs) |
| `InputCountMismatch` | Positional input count differs | [`reports_input_binding_errors`](../../crates/g0-ir/tests/runtime_executor.rs) |
| `UnknownInput` | Binding name unknown | [`reports_input_binding_errors`](../../crates/g0-ir/tests/runtime_executor.rs) |
| `MissingInput` | Required binding missing | [`typed_bindings_preserve_inputs_and_output_positions`](../../crates/g0-ir/tests/runtime_executor.rs) |
| `InputLengthMismatch` | Input element count differs | [`reports_input_binding_errors`](../../crates/g0-ir/tests/runtime_executor.rs) |
| `MissingRuntimeValue` | Planned value missing at point of use | Exception. Private liveness invariant for the validated schedule |
| `InvalidAttribute` | Wrong kernel attribute or operand type | Exception. Private dispatch guard after validation and typed binding |
| `ExecutionShapeMismatch` | Kernel result length differs from plan | Exception. Internal consistency check against inferred shape |
| `InvalidReduction` | Defensive runtime guard; structural validation rejects undefined empty lanes | [`empty_reductions_distinguish_sum_from_undefined_results`](../../crates/g0-ir/tests/runtime_executor.rs) |
| `InvalidIndices` | Gather index out of bounds, report node and reason | [`executes_gather_with_typed_integer_indices`](../../crates/g0-ir/tests/opset2_executor.rs) |
| `InputDTypeMismatch` | Typed input differs from declared dtype | [`executes_gather_with_typed_integer_indices`](../../crates/g0-ir/tests/opset2_executor.rs) |
| `StateMismatch` | State depth differs, report tensor counts | [`a_state_of_another_depth_is_rejected`](../../crates/g0-ir/tests/state.rs) |

## Corpus loading and result comparison (ConformanceError)

[Declaration](../../crates/g0-ir/src/conformance.rs)

| Variant | Trigger and diagnostic | Test or exception |
| --- | --- | --- |
| `Io` | Missing fixture, report path and I/O error | [`typed_manifest_must_match_graph_and_payload`](../../crates/g0-ir/tests/conformance_corpus.rs) |
| `Json` | Malformed manifest or graph, report path and JSON cause | [`typed_manifest_must_match_graph_and_payload`](../../crates/g0-ir/tests/conformance_corpus.rs) |
| `Corpus` | Descriptor or payload inconsistent, report case and reason | [`typed_manifest_must_match_graph_and_payload`](../../crates/g0-ir/tests/conformance_corpus.rs) |
| `InvalidRejection` | Backend rejects a valid graph as invalid, retain cause | [`emission_distinguishes_backend_limits_from_invalid_rejections`](../../crates/g0-ir/tests/conformance_corpus.rs) |
| `Mismatch` | Wrong result, report case and differing output index | [`typed_comparison_detects_numeric_and_structural_mismatches`](../../crates/g0-ir/tests/conformance_corpus.rs) |
