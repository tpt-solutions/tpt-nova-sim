// SPDX-License-Identifier: MIT OR Apache-2.0
//! ONNX policy inference with no third-party dependencies.
//!
//! The reader decodes the protobuf wire format directly and interprets a float32 subset of
//! ONNX. Any model that uses an operator outside the subset is rejected at load time, so
//! [`OnnxPolicy::run`] never fails on an unsupported node.
//!
//! Supported operators: `Gemm`, `MatMul`, `Add`, `Sub`, `Mul`, `Relu`, `Tanh`, `Sigmoid`,
//! `Identity`. Tensors must be float32 (`data_type` 1). Broadcasting follows NumPy rules.
//!
//! The model must have one graph input and one graph output. For a discrete action space the
//! output is read as logits and the arg-max is taken. For a box action space the output is
//! clamped to the bounds.

use std::collections::HashMap;
use std::path::Path;

use crate::{Action, ActionSpec, AgentError, PolicyInferenceDriver, Space};

const FLOAT: i64 = 1;

fn err(msg: impl Into<String>) -> AgentError {
    AgentError::Model(msg.into())
}

// ---------------------------------------------------------------------------------------------
// Protobuf wire format
// ---------------------------------------------------------------------------------------------

enum Value<'a> {
    Varint(u64),
    Fixed64(&'a [u8]),
    Bytes(&'a [u8]),
    Fixed32(&'a [u8]),
}

struct Proto<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Proto<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn varint(&mut self) -> Result<u64, AgentError> {
        let mut v = 0u64;
        for shift in (0..70).step_by(7) {
            let b = *self
                .buf
                .get(self.pos)
                .ok_or_else(|| err("truncated varint"))?;
            self.pos += 1;
            if shift >= 64 {
                return Err(err("varint too long"));
            }
            v |= u64::from(b & 0x7F) << shift;
            if b & 0x80 == 0 {
                return Ok(v);
            }
        }
        Err(err("varint too long"))
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], AgentError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| err("length overflow"))?;
        let s = self
            .buf
            .get(self.pos..end)
            .ok_or_else(|| err("truncated message"))?;
        self.pos = end;
        Ok(s)
    }

    fn done(&self) -> bool {
        self.pos >= self.buf.len()
    }

    /// Next `(field number, value)`, or `None` at the end of the message.
    fn next_field(&mut self) -> Result<Option<(u64, Value<'a>)>, AgentError> {
        if self.done() {
            return Ok(None);
        }
        let key = self.varint()?;
        let field = key >> 3;
        let value = match key & 7 {
            0 => Value::Varint(self.varint()?),
            1 => Value::Fixed64(self.take(8)?),
            2 => {
                let n = self.varint()? as usize;
                Value::Bytes(self.take(n)?)
            }
            5 => Value::Fixed32(self.take(4)?),
            other => return Err(err(format!("unsupported protobuf wire type {other}"))),
        };
        Ok(Some((field, value)))
    }
}

fn as_str(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

fn read_f32(b: &[u8]) -> f32 {
    f32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

/// Repeated varint field: packed (wire 2) or one value per tag (wire 0).
fn push_varints(out: &mut Vec<i64>, v: Value<'_>) -> Result<(), AgentError> {
    match v {
        Value::Varint(x) => out.push(x as i64),
        Value::Bytes(b) => {
            let mut p = Proto::new(b);
            while !p.done() {
                out.push(p.varint()? as i64);
            }
        }
        _ => return Err(err("expected varint field")),
    }
    Ok(())
}

/// Repeated float field: packed (wire 2) or one value per tag (wire 5).
fn push_floats(out: &mut Vec<f32>, v: Value<'_>) -> Result<(), AgentError> {
    match v {
        Value::Fixed32(b) => out.push(read_f32(b)),
        Value::Bytes(b) => out.extend(b.chunks_exact(4).map(read_f32)),
        _ => return Err(err("expected float field")),
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// ONNX structures
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
struct Tensor {
    dims: Vec<usize>,
    data: Vec<f32>,
}

impl Tensor {
    fn numel(&self) -> usize {
        self.dims.iter().product()
    }
}

#[derive(Clone, Debug)]
enum Attr {
    Float(f32),
    Int(i64),
    Other,
}

#[derive(Clone, Debug)]
struct Node {
    op: String,
    inputs: Vec<String>,
    outputs: Vec<String>,
    attrs: HashMap<String, Attr>,
}

impl Node {
    fn float_attr(&self, name: &str, default: f32) -> f32 {
        match self.attrs.get(name) {
            Some(Attr::Float(f)) => *f,
            _ => default,
        }
    }

    fn int_attr(&self, name: &str, default: i64) -> i64 {
        match self.attrs.get(name) {
            Some(Attr::Int(i)) => *i,
            _ => default,
        }
    }
}

const SUPPORTED_OPS: &[&str] = &[
    "Gemm", "MatMul", "Add", "Sub", "Mul", "Relu", "Tanh", "Sigmoid", "Identity",
];

fn parse_tensor(buf: &[u8]) -> Result<(String, Tensor), AgentError> {
    let mut p = Proto::new(buf);
    let mut name = String::new();
    let mut dims = Vec::new();
    let mut data_type = FLOAT;
    let mut float_data = Vec::new();
    let mut raw: &[u8] = &[];
    while let Some((f, v)) = p.next_field()? {
        match f {
            1 => push_varints(&mut dims, v)?,
            2 => {
                data_type = if let Value::Varint(x) = v {
                    x as i64
                } else {
                    return Err(err("bad data_type"));
                }
            }
            4 => push_floats(&mut float_data, v)?,
            8 => {
                if let Value::Bytes(b) = v {
                    name = as_str(b);
                }
            }
            9 => {
                if let Value::Bytes(b) = v {
                    raw = b;
                }
            }
            _ => {}
        }
    }
    if data_type != FLOAT {
        return Err(err(format!(
            "initializer '{name}' has data_type {data_type}; only float32 is supported"
        )));
    }
    let data: Vec<f32> = if raw.is_empty() {
        float_data
    } else {
        raw.chunks_exact(4).map(read_f32).collect()
    };
    let dims: Vec<usize> = dims.into_iter().map(|d| d.max(0) as usize).collect();
    let expected: usize = dims.iter().product();
    if data.len() != expected {
        return Err(err(format!(
            "tensor '{name}' has {} values for shape {dims:?}",
            data.len()
        )));
    }
    Ok((name, Tensor { dims, data }))
}

fn parse_attribute(buf: &[u8]) -> Result<(String, Attr), AgentError> {
    let mut p = Proto::new(buf);
    let mut name = String::new();
    let mut attr = Attr::Other;
    while let Some((f, v)) = p.next_field()? {
        match (f, v) {
            (1, Value::Bytes(b)) => name = as_str(b),
            (2, Value::Fixed32(b)) => attr = Attr::Float(read_f32(b)),
            (3, Value::Varint(x)) => attr = Attr::Int(x as i64),
            _ => {}
        }
    }
    Ok((name, attr))
}

fn parse_node(buf: &[u8]) -> Result<Node, AgentError> {
    let mut p = Proto::new(buf);
    let mut node = Node {
        op: String::new(),
        inputs: Vec::new(),
        outputs: Vec::new(),
        attrs: HashMap::new(),
    };
    while let Some((f, v)) = p.next_field()? {
        match (f, v) {
            (1, Value::Bytes(b)) => node.inputs.push(as_str(b)),
            (2, Value::Bytes(b)) => node.outputs.push(as_str(b)),
            (4, Value::Bytes(b)) => node.op = as_str(b),
            (5, Value::Bytes(b)) => {
                let (name, attr) = parse_attribute(b)?;
                node.attrs.insert(name, attr);
            }
            _ => {}
        }
    }
    if node.op.is_empty() {
        return Err(err("node without op_type"));
    }
    Ok(node)
}

/// Name and declared dims of a graph input or output (dims may be symbolic; those become 1).
fn parse_value_info(buf: &[u8]) -> Result<(String, Vec<Option<usize>>), AgentError> {
    let mut p = Proto::new(buf);
    let mut name = String::new();
    let mut dims = Vec::new();
    while let Some((f, v)) = p.next_field()? {
        match (f, v) {
            (1, Value::Bytes(b)) => name = as_str(b),
            (2, Value::Bytes(tp)) => {
                // TypeProto.tensor_type = 1; Tensor.shape = 2; Dimension.dim_value = 1.
                let mut tp = Proto::new(tp);
                while let Some((tf, tv)) = tp.next_field()? {
                    if let (1, Value::Bytes(tensor)) = (tf, tv) {
                        let mut t = Proto::new(tensor);
                        while let Some((ef, ev)) = t.next_field()? {
                            if let (2, Value::Bytes(shape)) = (ef, ev) {
                                let mut s = Proto::new(shape);
                                while let Some((sf, sv)) = s.next_field()? {
                                    if let (1, Value::Bytes(dim)) = (sf, sv) {
                                        let mut d = Proto::new(dim);
                                        let mut value = None;
                                        while let Some((df, dv)) = d.next_field()? {
                                            if let (1, Value::Varint(x)) = (df, dv) {
                                                value = Some(x as usize);
                                            }
                                        }
                                        dims.push(value.filter(|&x| x > 0));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    Ok((name, dims))
}

// ---------------------------------------------------------------------------------------------
// Evaluation
// ---------------------------------------------------------------------------------------------

fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>, AgentError> {
    let rank = a.len().max(b.len());
    (0..rank)
        .map(|i| {
            let da = if i + a.len() >= rank {
                a[i + a.len() - rank]
            } else {
                1
            };
            let db = if i + b.len() >= rank {
                b[i + b.len() - rank]
            } else {
                1
            };
            match (da, db) {
                (x, y) if x == y => Ok(x),
                (1, y) => Ok(y),
                (x, 1) => Ok(x),
                _ => Err(err(format!("shapes {a:?} and {b:?} do not broadcast"))),
            }
        })
        .collect()
}

/// Element-wise binary op with NumPy broadcasting.
fn broadcast_binary(
    a: &Tensor,
    b: &Tensor,
    f: impl Fn(f32, f32) -> f32,
) -> Result<Tensor, AgentError> {
    let dims = broadcast_shape(&a.dims, &b.dims)?;
    let index_map = |t: &Tensor| -> Vec<usize> {
        // Strides of `t` aligned to the output rank; broadcast dims get stride 0.
        let rank = dims.len();
        let offset = rank - t.dims.len();
        let mut strides = vec![0usize; rank];
        let mut s = 1usize;
        for i in (0..t.dims.len()).rev() {
            if t.dims[i] != 1 {
                strides[offset + i] = s;
            }
            s *= t.dims[i];
        }
        strides
    };
    let (sa, sb) = (index_map(a), index_map(b));
    let total: usize = dims.iter().product();
    let mut data = Vec::with_capacity(total);
    let mut idx = vec![0usize; dims.len()];
    for _ in 0..total {
        let ia: usize = idx.iter().zip(&sa).map(|(i, s)| i * s).sum();
        let ib: usize = idx.iter().zip(&sb).map(|(i, s)| i * s).sum();
        data.push(f(a.data[ia], b.data[ib]));
        for d in (0..dims.len()).rev() {
            idx[d] += 1;
            if idx[d] < dims[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    Ok(Tensor { dims, data })
}

fn matmul(a: &Tensor, b: &Tensor, trans_a: bool, trans_b: bool) -> Result<Tensor, AgentError> {
    if a.dims.len() != 2 || b.dims.len() != 2 {
        return Err(err("MatMul/Gemm operands must be 2-D"));
    }
    let (am, ak) = if trans_a {
        (a.dims[1], a.dims[0])
    } else {
        (a.dims[0], a.dims[1])
    };
    let (bk, bn) = if trans_b {
        (b.dims[1], b.dims[0])
    } else {
        (b.dims[0], b.dims[1])
    };
    if ak != bk {
        return Err(err(format!("inner dimensions differ: {ak} vs {bk}")));
    }
    let at = |t: &Tensor, trans: bool, i: usize, j: usize| -> f32 {
        if trans {
            t.data[j * t.dims[1] + i]
        } else {
            t.data[i * t.dims[1] + j]
        }
    };
    let mut out = vec![0.0f32; am * bn];
    for i in 0..am {
        for j in 0..bn {
            let mut acc = 0.0f32;
            for k in 0..ak {
                acc += at(a, trans_a, i, k) * at(b, trans_b, k, j);
            }
            out[i * bn + j] = acc;
        }
    }
    Ok(Tensor {
        dims: vec![am, bn],
        data: out,
    })
}

fn map_tensor(t: &Tensor, f: impl Fn(f32) -> f32) -> Tensor {
    Tensor {
        dims: t.dims.clone(),
        data: t.data.iter().map(|&x| f(x)).collect(),
    }
}

// ---------------------------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------------------------

/// A policy backed by an ONNX model.
#[derive(Debug, Clone)]
pub struct OnnxPolicy {
    nodes: Vec<Node>,
    initializers: HashMap<String, Tensor>,
    input_name: String,
    input_dims: Vec<usize>,
    output_name: String,
    obs_dim: usize,
}

impl OnnxPolicy {
    /// Load a model from a file. `obs_dim` is the observation length the model expects.
    pub fn load(path: impl AsRef<Path>, obs_dim: usize) -> Result<Self, AgentError> {
        let bytes =
            std::fs::read(path.as_ref()).map_err(|e| err(format!("cannot read model: {e}")))?;
        Self::from_bytes(&bytes, obs_dim)
    }

    /// Load a model from serialised ONNX bytes.
    pub fn from_bytes(bytes: &[u8], obs_dim: usize) -> Result<Self, AgentError> {
        let mut model = Proto::new(bytes);
        let mut graph: Option<&[u8]> = None;
        while let Some((f, v)) = model.next_field()? {
            if let (7, Value::Bytes(g)) = (f, v) {
                graph = Some(g);
            }
        }
        let graph = graph.ok_or_else(|| err("model has no graph"))?;

        let mut g = Proto::new(graph);
        let mut nodes = Vec::new();
        let mut initializers = HashMap::new();
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        while let Some((f, v)) = g.next_field()? {
            match (f, v) {
                (1, Value::Bytes(b)) => nodes.push(parse_node(b)?),
                (5, Value::Bytes(b)) => {
                    let (name, t) = parse_tensor(b)?;
                    initializers.insert(name, t);
                }
                (11, Value::Bytes(b)) => inputs.push(parse_value_info(b)?),
                (12, Value::Bytes(b)) => outputs.push(parse_value_info(b)?),
                _ => {}
            }
        }

        for n in &nodes {
            if !SUPPORTED_OPS.contains(&n.op.as_str()) {
                return Err(err(format!(
                    "operator '{}' is not supported by the built-in ONNX reader",
                    n.op
                )));
            }
        }
        let runtime_inputs: Vec<_> = inputs
            .iter()
            .filter(|(name, _)| !initializers.contains_key(name))
            .collect();
        let [(input_name, declared)] = runtime_inputs.as_slice() else {
            return Err(err("model must have exactly one runtime input"));
        };
        let [(output_name, _)] = outputs.as_slice() else {
            return Err(err("model must have exactly one output"));
        };
        // Use the declared shape when it is fully static and matches; otherwise [1, obs_dim].
        let input_dims = match declared.iter().copied().collect::<Option<Vec<usize>>>() {
            Some(d) if d.iter().product::<usize>() == obs_dim => d,
            _ => vec![1, obs_dim],
        };
        Ok(Self {
            nodes,
            initializers,
            input_name: input_name.clone(),
            input_dims,
            output_name: output_name.clone(),
            obs_dim,
        })
    }

    /// Run the model on one observation and return the output values.
    pub fn run(&self, observation: &[f64]) -> Result<Vec<f32>, AgentError> {
        if observation.len() != self.obs_dim {
            return Err(AgentError::DimensionMismatch {
                expected: self.obs_dim,
                got: observation.len(),
            });
        }
        let input = Tensor {
            dims: self.input_dims.clone(),
            data: observation.iter().map(|&v| v as f32).collect(),
        };
        let mut values: HashMap<&str, Tensor> = HashMap::new();
        values.insert(self.input_name.as_str(), input);
        for n in &self.nodes {
            let get = |name: &String| -> Result<&Tensor, AgentError> {
                values
                    .get(name.as_str())
                    .or_else(|| self.initializers.get(name))
                    .ok_or_else(|| err(format!("tensor '{name}' is not defined")))
            };
            let out = match n.op.as_str() {
                "Gemm" => {
                    let a = get(&n.inputs[0])?;
                    let b = get(&n.inputs[1])?;
                    let alpha = n.float_attr("alpha", 1.0);
                    let beta = n.float_attr("beta", 1.0);
                    let mut y = matmul(
                        a,
                        b,
                        n.int_attr("transA", 0) != 0,
                        n.int_attr("transB", 0) != 0,
                    )?;
                    y = map_tensor(&y, |x| alpha * x);
                    if let Some(name) = n.inputs.get(2).filter(|s| !s.is_empty()) {
                        let c = map_tensor(get(name)?, |x| beta * x);
                        y = broadcast_binary(&y, &c, |p, q| p + q)?;
                    }
                    y
                }
                "MatMul" => matmul(get(&n.inputs[0])?, get(&n.inputs[1])?, false, false)?,
                "Add" => broadcast_binary(get(&n.inputs[0])?, get(&n.inputs[1])?, |a, b| a + b)?,
                "Sub" => broadcast_binary(get(&n.inputs[0])?, get(&n.inputs[1])?, |a, b| a - b)?,
                "Mul" => broadcast_binary(get(&n.inputs[0])?, get(&n.inputs[1])?, |a, b| a * b)?,
                "Relu" => map_tensor(get(&n.inputs[0])?, |x| x.max(0.0)),
                "Tanh" => map_tensor(get(&n.inputs[0])?, f32::tanh),
                "Sigmoid" => map_tensor(get(&n.inputs[0])?, |x| 1.0 / (1.0 + (-x).exp())),
                "Identity" => get(&n.inputs[0])?.clone(),
                other => return Err(err(format!("operator '{other}' is not supported"))),
            };
            values.insert(n.outputs[0].as_str(), out);
        }
        let result = values
            .remove(self.output_name.as_str())
            .or_else(|| self.initializers.get(&self.output_name).cloned())
            .ok_or_else(|| err(format!("output '{}' was not produced", self.output_name)))?;
        Ok(result.data)
    }
}

impl PolicyInferenceDriver for OnnxPolicy {
    /// The trait is infallible, so a failed run returns zeros, clamped into the space. Use
    /// [`OnnxPolicy::run`] to see the error.
    fn infer(&mut self, observation: &[f64], action_space: &ActionSpec) -> Action {
        let out = self.run(observation).unwrap_or_default();
        match action_space {
            Space::Discrete(n) => {
                let best = out
                    .iter()
                    .take(*n as usize)
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map_or(0, |(i, _)| i as u32);
                Action::Discrete(best)
            }
            Space::Box { low, high } => Action::Continuous(
                (0..low.len())
                    .map(|i| f64::from(out.get(i).copied().unwrap_or(0.0)).clamp(low[i], high[i]))
                    .collect(),
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(name: &str) -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/data")
            .join(name)
    }

    #[test]
    fn linear_policy_steers_observation_to_zero() {
        let policy = OnnxPolicy::load(data("linear_policy.onnx"), 2).unwrap();
        let out = policy.run(&[1.0, -2.0]).unwrap();
        assert!(
            (out[0] + 1.0).abs() < 1e-6 && (out[1] - 2.0).abs() < 1e-6,
            "{out:?}"
        );
    }

    #[test]
    fn two_layer_mlp_matches_reference_output() {
        // mlp_policy.json holds the input and the output computed by NumPy when the model was made.
        let reference = std::fs::read_to_string(data("mlp_policy.json")).unwrap();
        let (input, expected) = parse_reference(&reference);
        let policy = OnnxPolicy::load(data("mlp_policy.onnx"), input.len()).unwrap();
        let out = policy.run(&input).unwrap();
        assert_eq!(out.len(), expected.len());
        for (a, b) in out.iter().zip(&expected) {
            assert!((f64::from(*a) - b).abs() < 1e-5, "{out:?} vs {expected:?}");
        }
    }

    /// Minimal reader for the fixture file: two number arrays under "input" and "output".
    fn parse_reference(text: &str) -> (Vec<f64>, Vec<f64>) {
        let grab = |key: &str| -> Vec<f64> {
            let start = text.find(&format!("\"{key}\"")).unwrap();
            let open = start + text[start..].find('[').unwrap();
            let close = open + text[open..].find(']').unwrap();
            text[open + 1..close]
                .split(',')
                .map(|s| s.trim().parse().unwrap())
                .collect()
        };
        (grab("input"), grab("output"))
    }

    #[test]
    fn driver_clamps_to_box_space() {
        let mut policy = OnnxPolicy::load(data("linear_policy.onnx"), 2).unwrap();
        let space = Space::boxed(vec![-0.5, -10.0], vec![0.5, 10.0]).unwrap();
        let a = policy.infer(&[1.0, -2.0], &space);
        assert_eq!(a, Action::Continuous(vec![-0.5, 2.0]));
        assert!(space.accepts(&a));
    }

    #[test]
    fn driver_picks_argmax_for_discrete_space() {
        let mut policy = OnnxPolicy::load(data("linear_policy.onnx"), 2).unwrap();
        // Output is [-1, 2] for input [1, -2], so the arg-max is index 1.
        assert_eq!(
            policy.infer(&[1.0, -2.0], &Space::discrete(2).unwrap()),
            Action::Discrete(1)
        );
    }

    #[test]
    fn wrong_observation_size_is_an_error() {
        let policy = OnnxPolicy::load(data("linear_policy.onnx"), 2).unwrap();
        assert!(matches!(
            policy.run(&[1.0]),
            Err(AgentError::DimensionMismatch { .. })
        ));
    }

    #[test]
    fn missing_model_is_an_error() {
        assert!(matches!(
            OnnxPolicy::load("does-not-exist.onnx", 2),
            Err(AgentError::Model(_))
        ));
    }

    #[test]
    fn unsupported_operator_is_rejected_at_load() {
        // Build a graph with a Conv node by hand: graph { node { op_type: "Conv" } }.
        fn field(tag: u8, payload: &[u8]) -> Vec<u8> {
            let mut v = vec![tag];
            v.push(payload.len() as u8);
            v.extend_from_slice(payload);
            v
        }
        let node = [field(0x22, b"Conv")].concat(); // field 4 (op_type), wire 2
        let graph = field(0x0a, &node); // field 1 (node), wire 2
        let model = field(0x3a, &graph); // field 7 (graph), wire 2
        assert!(
            matches!(OnnxPolicy::from_bytes(&model, 2), Err(AgentError::Model(m)) if m.contains("Conv"))
        );
    }

    #[test]
    fn broadcasting_follows_numpy_rules() {
        let a = Tensor {
            dims: vec![2, 1],
            data: vec![1.0, 2.0],
        };
        let b = Tensor {
            dims: vec![1, 3],
            data: vec![10.0, 20.0, 30.0],
        };
        let c = broadcast_binary(&a, &b, |x, y| x + y).unwrap();
        assert_eq!(c.dims, vec![2, 3]);
        assert_eq!(c.data, vec![11.0, 21.0, 31.0, 12.0, 22.0, 32.0]);
        let bad = Tensor {
            dims: vec![2],
            data: vec![0.0; 2],
        };
        assert!(broadcast_binary(&bad, &b, |x, _| x).is_err());
    }
}
