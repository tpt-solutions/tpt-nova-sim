// SPDX-License-Identifier: MIT OR Apache-2.0
//! Behavior trees (spec §4.4): an arena of nodes, a blackboard, and a hot-swappable evaluator.

use std::collections::BTreeMap;

/// Shared key/value store the tree reads and writes. Keys are names, values are numbers.
pub type Blackboard = BTreeMap<String, f64>;

/// Index of a node within a [`BehaviorTree`]'s arena.
pub type NodeId = usize;

/// Status returned by evaluating a node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BtState {
    #[default]
    Ready,
    Running,
    Success,
    Failure,
}

/// Leaf action: may mutate the blackboard and reports its own status.
pub type ActionFn = Box<dyn FnMut(&mut Blackboard) -> BtState + Send>;
/// Leaf condition: pure read of the blackboard.
pub type ConditionFn = Box<dyn Fn(&Blackboard) -> bool + Send>;

/// A behavior-tree node.
pub enum Node {
    /// Runs children in order. Fails on the first failure; running stops the sequence.
    Sequence(Vec<NodeId>),
    /// Runs children in order until one succeeds or is running.
    Selector(Vec<NodeId>),
    /// Leaf action.
    Action(ActionFn),
    /// Leaf condition: succeeds when true, fails when false.
    Condition(ConditionFn),
    /// Inverts Success and Failure; Running passes through.
    Inverter(NodeId),
}

/// Behavior tree component. Evaluation is memoryless: each tick re-walks from the root, so a
/// `Running` action is resumed by re-invoking it.
pub struct BehaviorTree {
    nodes: Vec<Node>,
    pub root_node: NodeId,
    pub blackboard: Blackboard,
    pub current_state: BtState,
}

impl BehaviorTree {
    /// Create a tree whose root is `nodes[root]`.
    pub fn new(nodes: Vec<Node>, root: NodeId) -> Option<Self> {
        if root >= nodes.len() {
            return None;
        }
        let child_ids_valid = nodes.iter().all(|n| match n {
            Node::Sequence(c) | Node::Selector(c) => c.iter().all(|&i| i < nodes.len()),
            Node::Inverter(c) => *c < nodes.len(),
            _ => true,
        });
        if !child_ids_valid {
            return None;
        }
        Some(Self {
            nodes,
            root_node: root,
            blackboard: Blackboard::new(),
            current_state: BtState::Ready,
        })
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }
}

/// Hot-swappable evaluation strategy for a tree.
pub trait BehaviorTreeEvalDriver {
    /// Evaluate the tree once and return the root status (also stored in `current_state`).
    fn tick(&mut self, tree: &mut BehaviorTree) -> BtState;
}

/// Straightforward recursive evaluator.
#[derive(Debug, Default, Clone, Copy)]
pub struct RecursiveEval;

impl RecursiveEval {
    fn eval(nodes: &mut [Node], id: NodeId, bb: &mut Blackboard) -> BtState {
        // Children are evaluated by index, so we take the child list out first to avoid
        // aliasing `nodes` while recursing.
        enum Plan {
            Children(Vec<NodeId>, bool),
            Inverted(NodeId),
            Done(BtState),
        }
        let plan = match &mut nodes[id] {
            Node::Sequence(c) => Plan::Children(c.clone(), true),
            Node::Selector(c) => Plan::Children(c.clone(), false),
            Node::Inverter(c) => Plan::Inverted(*c),
            Node::Action(f) => Plan::Done(f(bb)),
            Node::Condition(f) => Plan::Done(if f(bb) {
                BtState::Success
            } else {
                BtState::Failure
            }),
        };
        match plan {
            Plan::Done(s) => s,
            Plan::Inverted(c) => match Self::eval(nodes, c, bb) {
                BtState::Success => BtState::Failure,
                BtState::Failure => BtState::Success,
                other => other,
            },
            Plan::Children(children, is_sequence) => {
                // Sequence: stop on Failure/Running, succeed if all succeed.
                // Selector: stop on Success/Running, fail if all fail.
                let (stop_on, default) = if is_sequence {
                    (BtState::Failure, BtState::Success)
                } else {
                    (BtState::Success, BtState::Failure)
                };
                for c in children {
                    let s = Self::eval(nodes, c, bb);
                    if s == stop_on || s == BtState::Running {
                        return s;
                    }
                }
                default
            }
        }
    }
}

impl BehaviorTreeEvalDriver for RecursiveEval {
    fn tick(&mut self, tree: &mut BehaviorTree) -> BtState {
        let root = tree.root_node;
        let (nodes, blackboard) = split_tree(tree);
        let state = Self::eval(nodes, root, blackboard);
        tree.current_state = state;
        state
    }
}

fn split_tree(tree: &mut BehaviorTree) -> (&mut [Node], &mut Blackboard) {
    let BehaviorTree {
        nodes, blackboard, ..
    } = tree;
    (nodes.as_mut_slice(), blackboard)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn action(f: impl FnMut(&mut Blackboard) -> BtState + Send + 'static) -> Node {
        Node::Action(Box::new(f))
    }

    fn cond(f: impl Fn(&Blackboard) -> bool + Send + 'static) -> Node {
        Node::Condition(Box::new(f))
    }

    #[test]
    fn sequence_runs_all_children_on_success() {
        let nodes = vec![
            Node::Sequence(vec![1, 2]),
            action(|bb| {
                *bb.entry("a".into()).or_default() += 1.0;
                BtState::Success
            }),
            action(|bb| {
                *bb.entry("b".into()).or_default() += 1.0;
                BtState::Success
            }),
        ];
        let mut tree = BehaviorTree::new(nodes, 0).unwrap();
        assert_eq!(RecursiveEval.tick(&mut tree), BtState::Success);
        assert_eq!(tree.blackboard["a"], 1.0);
        assert_eq!(tree.blackboard["b"], 1.0);
        assert_eq!(tree.current_state, BtState::Success);
    }

    #[test]
    fn sequence_short_circuits_on_failure() {
        let nodes = vec![
            Node::Sequence(vec![1, 2]),
            cond(|_| false),
            action(|bb| {
                bb.insert("ran".into(), 1.0);
                BtState::Success
            }),
        ];
        let mut tree = BehaviorTree::new(nodes, 0).unwrap();
        assert_eq!(RecursiveEval.tick(&mut tree), BtState::Failure);
        assert!(!tree.blackboard.contains_key("ran"));
    }

    #[test]
    fn selector_falls_through_to_alternative() {
        let nodes = vec![
            Node::Selector(vec![1, 2]),
            cond(|bb| bb.get("battery").copied().unwrap_or(0.0) > 0.5),
            action(|bb| {
                bb.insert("mode".into(), 2.0);
                BtState::Success
            }),
        ];
        let mut tree = BehaviorTree::new(nodes, 0).unwrap();
        assert_eq!(RecursiveEval.tick(&mut tree), BtState::Success);
        assert_eq!(tree.blackboard["mode"], 2.0);
    }

    #[test]
    fn running_propagates_and_resumes() {
        let mut count = 0;
        let nodes = vec![
            Node::Sequence(vec![1, 2]),
            action(move |bb| {
                count += 1;
                bb.insert("count".into(), f64::from(count));
                if count < 3 {
                    BtState::Running
                } else {
                    BtState::Success
                }
            }),
            cond(|_| true),
        ];
        let mut tree = BehaviorTree::new(nodes, 0).unwrap();
        let mut driver = RecursiveEval;
        assert_eq!(driver.tick(&mut tree), BtState::Running);
        assert_eq!(driver.tick(&mut tree), BtState::Running);
        assert_eq!(driver.tick(&mut tree), BtState::Success);
    }

    #[test]
    fn inverter_flips_results() {
        let nodes = vec![Node::Inverter(1), cond(|_| false)];
        let mut tree = BehaviorTree::new(nodes, 0).unwrap();
        assert_eq!(RecursiveEval.tick(&mut tree), BtState::Success);
    }

    #[test]
    fn invalid_child_indices_are_rejected() {
        assert!(BehaviorTree::new(vec![Node::Sequence(vec![5])], 0).is_none());
        assert!(BehaviorTree::new(vec![cond(|_| true)], 3).is_none());
    }
}
