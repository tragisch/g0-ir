"""Run one targeted Bazel acceptance test per fault in an isolated copy of HEAD."""
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from tools.testing.native_tests import enter_checkout
from tools.mantra import pilot


def faults(root):
    # Requirement, acceptance test, source, then one or more exact replacements.
    state = "crates/g0-ir/src/validation/state.rs"
    malformed = "validation_rejects_malformed_pairs"
    yield "STA-001", malformed, state, "graph.inputs.get(pair.input)", "graph.inputs.get(pair.input.min(graph.inputs.len() - 1))"
    yield "STA-001", malformed, state, "input_value.tensor.dtype != output_value.tensor.dtype", "false"

    memory = "crates/g0-ir/src/backends/memory.rs"
    select = "memory_plan_selects_the_smallest_sufficient_slot"
    yield "MEM-002", select, memory, ".next()", ".next_back()"
    yield "MEM-002", select, memory, "range((ty, size, 0)", "range((ty, 0, 0)"
    yield ("MEM-002", "memory_plan_breaks_capacity_ties_by_slot_id", memory, ".next()",
           ".min_by_key(|k| (k.1, std::cmp::Reverse(k.2)))")
    yield ("MEM-002", "memory_plan_keeps_equal_sized_different_dtypes_apart", memory,
           "let ty = graph.values[i].tensor.dtype.as_str();", 'let ty = "any";')
    width = "memory_plan_counts_promoted_widths"
    yield ("MEM-005", width, memory, "DType::Float16 | DType::BFloat16 | DType::Float32 => 4",
           "DType::Float16 | DType::BFloat16 => 2, DType::Float32 => 4")
    yield ("MEM-005", width, memory, "DType::Int32 | DType::Int64 | DType::Float64 => 8",
           "DType::Int32 => 4, DType::Int64 | DType::Float64 => 8")
    live = "memory_plan_reuses_only_disjoint_lifetimes_and_preserves_outputs"
    yield "MEM-005", live, memory, "Operation::Input => continue,", "Operation::Input => { tensor.slot = Some(0); continue; }"
    yield "MEM-005", live, memory, "plan.constant_bytes =", "tensor.slot = Some(0); plan.constant_bytes ="
    yield "MEM-005", live, memory, "temporary_bytes: 0,", "temporary_bytes: 1,"
    depth = "memory_plan_checks_state_depth_and_sum"
    totals = "memory_plan_checks_constant_and_temporary_sums"
    yield "MEM-007", depth, memory, "size.checked_mul(pair.depth).ok_or_else(overflow)?", "size.wrapping_mul(pair.depth)"
    yield ("MEM-007", depth, memory, ".checked_add(size.checked_mul(pair.depth).ok_or_else(overflow)?)\n"
           "                .ok_or_else(overflow)?", ".wrapping_add(size.checked_mul(pair.depth).ok_or_else(overflow)?)")
    yield ("MEM-007", totals, memory, "plan.constant_bytes.checked_add(size).ok_or_else(overflow)?",
           "plan.constant_bytes.wrapping_add(size)")
    yield "MEM-007", totals, memory, ".checked_add(size)\n                        .ok_or_else(overflow)?", ".wrapping_add(size)"

    reader = "crates/g0-ir/src/serialization/json.rs"
    versions = "if !READABLE_FORMAT_VERSIONS"
    for v in (1, 2, 3):
        yield ("JSON-005", "json_upgrades_each_historical_layout_to_v4", reader, versions,
               f"if format_version == {v} || !READABLE_FORMAT_VERSIONS")
    yield ("JSON-005", "json_reader_rejects_unsupported_format_version", reader, versions,
           "if format_version != 99 && !READABLE_FORMAT_VERSIONS")
    unknown = "unknown_members_are_dropped_without_losing_metadata"
    for field in ("root", "nodes[]", "values[]", "tensor"):
        read = f'expect_object(value, "{field}")?;'
        obj = "root" if field == "root" else "object"
        yield ("JSON-005", unknown, reader, read, read + f' if {obj}.contains_key("extension") '
               '{ return Err(JsonError::Schema("unexpected extension".into())); }')
    yield ("JSON-005", unknown, reader, 'metadata: read_string_map(required(object, "metadata", "node")?, "node.metadata")?,',
           'metadata: BTreeMap::new(),')
    order = "canonical_root_order_matches_document_table"
    spec = "crates/g0-ir/spec/g0-ir-json.md"
    lines = (root / spec).read_text().splitlines(keepends=True)
    state, values, nodes = [line for line in lines if line.startswith(("| `state` ", "| `values` ", "| `nodes` "))]
    yield "JSON-008", order, spec, state + values + nodes, values + nodes + state
    source = (root / reader).read_text()
    start = source.index("    if !graph.state.is_empty() {")
    end = source.index(r'    json.push_str(",\"values\":[");', start)
    close = '    json.push_str("]}");\n    json\n}'
    yield "JSON-008", order, reader, source[start:end], "", close, "    json.push(']');\n" + source[start:end] + "    json.push('}');\n    json\n}"
    yield "JSON-008", order, reader, "if !graph.state.is_empty() {", "if true {"
    parse = "    from_json_with_dimensions(input, &BTreeMap::new())"
    yield ("JSON-008", "reader_accepts_state_after_nodes_and_restores_canonical_bytes", reader, parse,
           r'    if input.find("\"state\":") > input.find("\"nodes\":") { return Err(JsonError::Schema("state after nodes".into())); }'
           + "\n" + parse)

    yield ("WGT-004", "corrupted_index_is_rejected", "crates/g0-ir/src/weights.rs",
           "if xxh64(&bytes[index_start..cursor.offset]) != expected", "if false && xxh64(&bytes[index_start..cursor.offset]) != expected")
    yield ("QNT-005", "executes_linearly_quantized_int8_uint8_int4_uint4_weights", "crates/g0-ir/src/kernels/quantization.rs",
           "axis_coord / block_size", "0 * axis_coord / block_size")
    yield ("OPT-005", "matmul_elides_only_redundant_batch_expansion", "crates/g0-ir/src/optimizer/mod.rs",
           "expanded_matmul_operands(graph, node, &optimized, &mut mapped_inputs);", "")
    yield ("STA-002", "mixed_delays_keep_independent_histories_across_retry", "crates/g0-ir/src/runtime/state.rs",
           "(self.next + 1) % self.slots.len()", "0")
    yield ("MEM-005", "optimized_memory_sums_mixed_delays", "crates/g0-ir/src/backends/memory.rs",
           "size.checked_mul(pair.depth)", "size.checked_mul(1)")
    yield ("JSON-008", "canonical_numeric_forms_and_range_checks", "crates/g0-ir/src/serialization/json.rs",
           "!self.text.contains('e') && !self.text.contains('E')", "!self.text.contains('e')")
    yield ("CAP-004", "profile_accepts_conv2d_with_and_without_bias_but_not_dilated", "crates/g0-ir/src/backends/capabilities.rs",
           "pads[0] != pads[2] || pads[1] != pads[3]", "pads[0] != pads[2]")
    yield ("CAP-008", "optimization_can_remove_an_unsupported_constant_operation", "crates/g0-ir/src/backends/mod.rs",
           "plan(graph.clone(), capabilities)", "plan(optimize(graph)?, capabilities)")
    yield ("RUST-002", "generated_bindings_keep_distinct_values_and_owned_tuple_outputs", "crates/g0-ir/src/emitters/rust/mod.rs",
           "while !used.insert(name.clone())", "while !used.insert(name.clone()) && false")
    yield ("RUST-003", "emission_schedules_dependencies_before_consumers", "crates/g0-ir/src/emitters/rust/graph.rs",
           "let order = crate::validation::topological_order(graph)?;", "let order = graph.nodes.iter().map(|n| n.id).collect::<Vec<_>>();")
    yield ("CLI-004", "cli_specializes_and_runs_typed_inputs", "crates/g0-ir/src/cli/reference.rs",
           "DType::Float64 => TensorValue::F64(vec![0.0; count])", "DType::Float64 => TensorValue::F64(vec![1.0; count])")
    yield ("PLG-002", "an_external_backend_gets_the_checked_optimized_graph_on_stdin", "crates/g0-ir/src/cli/mod.rs",
           "plugin_args.push(\"--no-optimize\".into());", "plugin_args.push(\"--optimize\".into());")

    yield ("NUM-015", "matmul_widens_rounded_products_for_plain_batched_and_packed_weights", "crates/g0-ir/src/kernels/matmul_tiles.rs",
           "(weight * v[j]).to_f64()", "weight.to_f64() * v[j].to_f64()")
    yield ("NUM-015", "matmul_widens_rounded_products_for_plain_batched_and_packed_weights", "crates/g0-ir/src/kernels/matmul_tiles.rs",
           "sums[r][j] += (weight * v[j]).to_f64();", "sums[r][j] = ((sums[r][j] as f32) + (weight * v[j]).to_f64() as f32) as f64;")
    yield ("NUM-016", "matmul_widens_rounded_products_for_plain_batched_and_packed_weights", "crates/g0-ir/src/emitters/rust/helpers/matmul.rs",
           "zip(packed.chunks_exact(k * 32))", "zip(packed.chunks_exact(k * 32).rev())")
    yield ("NUM-015", "convolution_starts_with_bias_before_adding_rounded_products", "crates/g0-ir/src/kernels/convolution_naive.rs",
           "sum += product.to_f64();", "sum = (sum + product.to_f64()) as f32 as f64;")
    yield ("NUM-015", "convolution_starts_with_bias_before_adding_rounded_products", "crates/g0-ir/src/kernels/convolution_naive.rs",
           "let mut sum = initial.to_f64();", "let mut sum = 0.0f64;", "out_x] = F::from_f64(sum);", "out_x] = F::from_f64(sum + initial.to_f64());")
    yield ("NUM-015", "convolution_starts_with_bias_before_adding_rounded_products", "crates/g0-ir/src/kernels/convolution.rs",
           "plane.fill(bias[index % out_channels]);", "plane.fill(F::ZERO);")
    yield ("NUM-019", "numerical_tests::convolution_serial_and_parallel_match_scalar_bits", "crates/g0-ir/src/kernels/convolution.rs",
           "            for chunk in chunks {", "            for chunk in chunks.skip(1) {")
    yield ("NUM-019", "convolution_preserves_small_terms_across_tiles_and_channel_chunks", "crates/g0-ir/src/kernels/matmul_tiles.rs",
           "for p in 0..k {\n        let v = &b", "for p in (0..k).rev() {\n        let v = &b")
    yield ("NUM-020", "double_products_retain_the_low_bit", "crates/g0-ir/src/kernels/matmul_tiles.rs",
           "(weight * v[j]).to_f64()", "(weight * v[j]).to_f64() as f32 as f64")
    yield ("NUM-015", "conv2d_fast_path_rounds_like_the_plain_loop", "crates/g0-ir/src/kernels/matmul_tiles.rs",
           "F::from_f64(sums[r][j]);", "F::from_f64(sums[r][j].trunc());")
    yield ("NUM-021", "shifted_logits_preserve_odds_except_in_fully_masked_lanes", "crates/g0-ir/src/kernels/reductions.rs",
           "(0..width).all(|position| input[base + position * inner] == mask_value)", "(0..width).any(|position| input[base + position * inner] == mask_value)")
    yield ("NUM-022", "normalization_uses_channel_statistics_and_population_moments", "crates/g0-ir/src/kernels/normalization.rs",
           "let inverse = F::ONE / (variance + epsilon).sqrt();", "let inverse = F::ONE / variance.sqrt();")
    yield ("NUM-023", "dilated_groups_and_padded_pooling_match_hand_computed_windows", "crates/g0-ir/src/kernels/pooling.rs",
           "Pool::AverageIncludePad => accumulator / F::from_usize(kernel[0] * kernel[1]),", "Pool::AverageIncludePad => accumulator / F::from_usize(count),")

    # Previously observed Rust defects and silent execution/integrity faults.
    yield ("RUST-002", "generated_bindings_cannot_shadow_helpers_or_contain_invalid_unicode",
           "crates/g0-ir/src/emitters/rust/mod.rs", 'if name.starts_with("g0_ir_") {', 'if false {')
    yield ("RUST-002", "generated_bindings_cannot_shadow_helpers_or_contain_invalid_unicode",
           "crates/g0-ir/src/emitters/rust/mod.rs", "character.is_ascii_alphanumeric()", "character.is_alphanumeric()")
    yield ("RUST-009", "delayed_state_fields_do_not_collide_with_user_bindings",
           "crates/g0-ir/src/emitters/rust/state.rs", "while !fields.insert(name.clone())", "while false && !fields.insert(name.clone())")
    yield ("RUST-010", "rust_emission_rejects_overflow_before_optimization", "crates/g0-ir/src/backends/memory.rs",
           ".filter(|&n| n <= isize::MAX as usize)", "")
    yield ("RUST-010", "rust_emission_rejects_overflow_before_optimization", "crates/g0-ir/src/validation/structure.rs",
           "crate::backends::memory::bytes(&value.tensor)\n            .map_err(|_| ValidationError::TensorSizeOverflow { value: value.id })?;",
           "let _ = value;")
    yield ("NUM-015", "generated_matmul_serial_and_parallel_match_scalar_bits",
           "crates/g0-ir/src/emitters/rust/helpers/matmul.rs", "output.chunks_mut(chunk_size * n).enumerate()",
           "output.chunks_mut(chunk_size * n).enumerate().skip(1)")
    yield ("CAP-001", "profiles_without_the_newer_keys_keep_their_old_meaning",
           "crates/g0-ir/src/backends/capabilities.rs", "PROFILE_DEFAULT_OPSET_VERSIONS: [u32; 4] = [1, 2, 3, 4]",
           "PROFILE_DEFAULT_OPSET_VERSIONS: [u32; 5] = [1, 2, 3, 4, 5]")
    yield ("WGT-005", "corrupted_blob_is_rejected", "crates/g0-ir/src/weights.rs",
           "if xxh64(&bytes[entry.offset..end]) != expected", "if false && xxh64(&bytes[entry.offset..end]) != expected")
    yield ("WGT-005", "corrupted_blob_is_rejected", "crates/g0-ir/src/weights.rs",
           "if xxh64(blob) != expected", "if false && xxh64(blob) != expected")
    yield ("PLG-006", "file_output_checks_every_path_before_writing", "crates/g0-ir/src/cli/output.rs",
           "!target.starts_with(root)", "!target.starts_with(root) && false")

    # Regressions for exact integer attributes, shapes, plugin references and readers.
    yield ("OPS-036", "integer_range_preserves_exact_attributes_and_lengths", "crates/g0-ir/src/runtime/evaluation.rs",
           ".and_then(crate::graph::range_integer)", ".and_then(|v| crate::graph::range_integer(v).map(|v| v as f64 as i64))")
    yield ("OPS-036", "integer_range_preserves_exact_attributes_and_lengths", "crates/g0-ir/src/emitters/rust/operations.rs",
           'crate::graph::range_integer(&node.attributes["start"])',
           'crate::graph::range_integer(&node.attributes["start"]).map(|v| v as f64 as i64)')
    yield ("OPS-009", "concat_and_pad_reject_shape_overflow_in_builders_and_edited_graphs", "crates/g0-ir/src/graph/operators.rs",
           "shape[axis].checked_add(tensor.shape[axis])", "Some(shape[axis].wrapping_add(tensor.shape[axis]))")
    yield ("OPS-009", "concat_and_pad_reject_shape_overflow_in_builders_and_edited_graphs", "crates/g0-ir/src/graph/operators.rs",
           "dim.checked_add(pads[index])?\n                    .checked_add(pads[index + input_tensor.shape.len()])",
           "Some(dim.wrapping_add(pads[index]).wrapping_add(pads[index + input_tensor.shape.len()]))")
    yield ("NUM-011", "empty_reductions_distinguish_sum_from_undefined_results", "crates/g0-ir/src/validation/reduction.rs",
           "&& axes.iter().any(|&axis| input.shape[axis] == 0)", "&& false")
    yield ("PLG-002", "cli_preserves_quantized_references_supported_by_the_plugin", "crates/g0-ir/src/cli/mod.rs",
           "!capabilities.supports_external_weights", "true")
    yield ("JSON-002", "json_reader_rejects_duplicate_members", "crates/g0-ir/src/serialization/json.rs",
           "if object.contains_key(&key)", "if false && object.contains_key(&key)")
    yield ("WGT-002", "package_overlap_detection_preserves_unsorted_entries_and_boundaries", "crates/g0-ir/src/weights.rs",
           "if entry.offset < end", "if false && entry.offset < end")
    yield ("TYP-001", "overflowing_tensor_shapes_fail_without_wrapping", "crates/g0-ir/src/graph/shape.rs",
           "count.checked_mul(dim.max(1))", "Some(count.wrapping_mul(dim.max(1)))")


def mutate(source, edits):
    for i in range(0, len(edits), 2):
        old, new = edits[i:i + 2]
        if source.count(old) != 1 or old == new:
            raise ValueError(f"expected a unique change for {old!r}")
        source = source.replace(old, new)
    return source


def verdict(code, log, name):
    if code == 3 and f"test {name} ... FAILED" in log and "test result: FAILED. 0 passed; 1 failed;" in log:
        return "detected"
    if code == 0 and f"test {name} ... ok" in log and "test result: ok. 1 passed; 0 failed;" in log:
        return "survived"
    return "invalid"


def run(root, selected, output):
    records = pilot.catalog(root)
    _, tests = pilot.annotations(root, records)
    aliases = pilot.consolidated_successors(records)
    probes = []
    for index, (key, name, file, *edits) in enumerate(faults(root), 1):
        key = "REQ-" + key
        if selected and key not in selected:
            continue
        target, = (label for (label, test), (links, _) in tests.items()
                   if test == name and any(aliases.get(link, link) == key and kind == "verifies"
                                           for link, kind in links.items()))
        probes.append(dict(id=f"{index:02}-{key}", requirement=key, target=target,
                           test=name, file=file, edits=edits))
    unknown = selected - {p["requirement"] for p in probes}
    if unknown:
        raise ValueError(f"no mutations for {sorted(unknown)}")

    # Run integrity, state and overflow probes first, retaining stable catalog numbers.
    critical = {"REQ-STA-001", "REQ-STA-002", "REQ-MEM-007", "REQ-MEM-005", "REQ-WGT-004", "REQ-QNT-005", "REQ-WGT-005", "REQ-PLG-006",
                "REQ-RUST-002", "REQ-RUST-009", "REQ-RUST-010", "REQ-NUM-019"}
    probes.sort(key=lambda p: p["requirement"] not in critical)
    cmd = ["bazel", "test", "--lockfile_mode=error", "--color=no", "--curses=no",
           "--nocache_test_results", "--test_output=all"]
    baseline = subprocess.run(cmd + sorted({p["target"] for p in probes}), cwd=root,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (output / "baseline.log").write_text(baseline.stdout)
    baseline.check_returncode()
    for p in probes:
        name = p["test"]
        if f"test {name} ... ok" not in baseline.stdout:
            raise ValueError(f"missing passing baseline for {name}")
        path = root / p["file"]
        original = path.read_text()
        try:
            path.write_text(mutate(original, p["edits"]))
            result = subprocess.run(cmd + ["--test_arg=--exact", "--test_arg=" + name, p["target"]],
                                    cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            (output / (p["id"] + ".log")).write_text(result.stdout)
            p["result"] = verdict(result.returncode, result.stdout, name)
            print(p["id"], p["result"], flush=True)
        finally:
            path.write_text(original)
    return probes


def main(args):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "G0-IR"
        subprocess.run(["git", "clone", "--quiet", "--local", "--no-hardlinks", pilot.ROOT, root], check=True)
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        output = pilot.ROOT / "target/mutations" / Path(tmp).name
        output.mkdir(parents=True)
        print(f"{revision} · {output}", flush=True)
        try:
            probes = run(root, set(args), output)
        finally:
            subprocess.run(["bazel", "clean", "--expunge"], cwd=root, check=True)
    counts = Counter(p["result"] for p in probes)
    report = dict(revision=revision, counts=counts, probes=probes)
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(dict(counts))
    return int(counts["detected"] != len(probes))


if __name__ == "__main__":
    enter_checkout()
    sys.exit(main(sys.argv[1:]))
