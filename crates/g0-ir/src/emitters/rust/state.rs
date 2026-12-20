use super::*;

/// Emits `pub struct {Name}State` (zero-initialized by `Default`) and
/// `pub fn step_{name}(state, inputs...)`, which calls `run_{name}` with the
/// state inputs taken from `state`, stores the state outputs back, and returns
/// the remaining outputs.
///
/// A pair of depth `k > 1` (input `h`) also gets `h_delay`, a ring buffer of
/// the `k - 1` later outputs, and `h_delay_next`, the slot of the oldest one;
/// each step moves that oldest output into `h` and stores the new output in
/// its slot, as `ReferenceExecutor::execute_step` does.
// links: DES-STA-003
// satisfies: REQ-STA-003
// satisfies: REQ-STA-009
// links: DES-RUST-002
// satisfies: REQ-RUST-009
pub(super) fn emit_state_step(
    graph: &Graph,
    names: &[String],
    code: &mut String,
) -> Result<(), ValidationError> {
    let function = sanitize_identifier(&graph.name);
    let state_type = format!("{}State", pascal_case(&function));
    let parameter = |position: usize| names[graph.inputs[position].0].clone();
    let pair_of_input =
        |position: usize| graph.state.iter().position(|pair| pair.input == position);
    let pair_of_output =
        |position: usize| graph.state.iter().position(|pair| pair.output == position);
    let mut fields: std::collections::HashSet<_> = graph
        .state
        .iter()
        .map(|pair| parameter(pair.input))
        .collect();
    let mut allocate = |mut name: String| {
        while !fields.insert(name.clone()) {
            name.push('_');
        }
        name
    };
    let delays: std::collections::HashMap<_, _> = graph
        .state
        .iter()
        .filter(|pair| pair.depth > 1)
        .map(|pair| {
            (
                pair.input,
                (
                    allocate(format!("{}_delay", parameter(pair.input))),
                    allocate(format!("{}_delay_next", parameter(pair.input))),
                ),
            )
        })
        .collect();
    let delay = |position: usize| &delays[&position].0;
    let delay_next = |position: usize| &delays[&position].1;

    writeln!(
        code,
        "/// Recurrent state of `step_{function}`: one field per state input of the graph, the value the next step reads."
    )
    .expect("write to string");
    writeln!(
        code,
        "#[derive(Clone, Debug, PartialEq)]\npub struct {state_type} {{"
    )
    .expect("write to string");
    for pair in &graph.state {
        let element = rust_type(graph, graph.inputs[pair.input]);
        writeln!(code, "    pub {}: Vec<{element}>,", parameter(pair.input))
            .expect("write to string");
        if pair.depth > 1 {
            writeln!(
                code,
                "    /// Ring buffer of the {} later outputs of `{}`; `{}` is the oldest.",
                pair.depth - 1,
                parameter(pair.input),
                delay_next(pair.input)
            )
            .expect("write to string");
            writeln!(
                code,
                "    pub {}: Vec<Vec<{element}>>,\n    pub {}: usize,",
                delay(pair.input),
                delay_next(pair.input)
            )
            .expect("write to string");
        }
    }
    code.push_str("}\n");
    writeln!(
        code,
        "impl Default for {state_type} {{\n    fn default() -> Self {{\n        Self {{"
    )
    .expect("write to string");
    for pair in &graph.state {
        let input = graph.inputs[pair.input];
        let zero = match rust_type(graph, input) {
            "bool" => "false",
            "i64" => "0i64",
            "f64" => "0.0f64",
            _ => "0.0f32",
        };
        let count = element_count(&graph.values[input.0].tensor.shape);
        writeln!(
            code,
            "            {}: vec![{zero}; {count}],",
            parameter(pair.input),
        )
        .expect("write to string");
        if pair.depth > 1 {
            writeln!(
                code,
                "            {}: vec![vec![{zero}; {count}]; {}],\n            {}: 0,",
                delay(pair.input),
                pair.depth - 1,
                delay_next(pair.input)
            )
            .expect("write to string");
        }
    }
    code.push_str("        }\n    }\n}\n");

    writeln!(
        code,
        "/// Runs one step of `run_{function}`: state inputs come from `state`, state outputs are stored back."
    )
    .expect("write to string");
    writeln!(
        code,
        "pub fn step_{function}(\n    state: &mut {state_type},"
    )
    .expect("write to string");
    for position in 0..graph.inputs.len() {
        if pair_of_input(position).is_none() {
            writeln!(
                code,
                "    {}: &[{}],",
                parameter(position),
                rust_type(graph, graph.inputs[position])
            )
            .expect("write to string");
        }
    }
    let returned = (0..graph.outputs.len())
        .filter(|position| pair_of_output(*position).is_none())
        .collect::<Vec<_>>();
    let return_type = match returned.as_slice() {
        [] => String::new(),
        [single] => format!("Vec<{}>", rust_type(graph, graph.outputs[*single])),
        many => format!(
            "({})",
            many.iter()
                .map(|position| format!("Vec<{}>", rust_type(graph, graph.outputs[*position])))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    };
    if returned.is_empty() {
        code.push_str(") {\n");
    } else {
        writeln!(code, ") -> {return_type} {{").expect("write to string");
    }
    let arguments = (0..graph.inputs.len())
        .map(|position| match pair_of_input(position) {
            Some(pair) => format!("&state.{}", parameter(graph.state[pair].input)),
            None => parameter(position),
        })
        .collect::<Vec<_>>()
        .join(", ");
    let bindings = (0..graph.outputs.len())
        .map(|position| format!("output_{position}"))
        .collect::<Vec<_>>();
    let pattern = if bindings.len() == 1 {
        bindings[0].clone()
    } else {
        format!("({})", bindings.join(", "))
    };
    writeln!(code, "    let {pattern} = run_{function}({arguments});").expect("write to string");
    for (position, binding) in bindings.iter().enumerate() {
        let Some(pair) = pair_of_output(position) else {
            continue;
        };
        let pair = graph.state[pair];
        if pair.depth == 1 {
            writeln!(code, "    state.{} = {binding};", parameter(pair.input))
                .expect("write to string");
        } else {
            let (field, ring, next) = (
                parameter(pair.input),
                delay(pair.input),
                delay_next(pair.input),
            );
            writeln!(
                code,
                "    state.{field} = std::mem::replace(&mut state.{ring}[state.{next}], {binding});\n    state.{next} = (state.{next} + 1) % {};",
                pair.depth - 1
            )
            .expect("write to string");
        }
    }
    let result = match returned.as_slice() {
        [] => String::new(),
        [single] => format!("output_{single}"),
        many => format!(
            "({})",
            many.iter()
                .map(|position| format!("output_{position}"))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    };
    if returned.is_empty() {
        code.push_str("}\n");
    } else {
        writeln!(code, "    {result}\n}}").expect("write to string");
    }
    Ok(())
}

fn pascal_case(identifier: &str) -> String {
    let mut output = String::new();
    let mut upper = true;
    for character in identifier.chars() {
        if character == '_' {
            upper = true;
        } else if upper {
            output.extend(character.to_uppercase());
            upper = false;
        } else {
            output.push(character);
        }
    }
    if output.is_empty() || output.starts_with(|c: char| c.is_numeric()) {
        output.insert(0, 'G');
    }
    output
}
