// SPDX-License-Identifier: MIT OR Apache-2.0
//! URDF importer: links and joints forming a kinematic tree.

use std::collections::{BTreeMap, BTreeSet};

use crate::xml::{self, Element};
use crate::{ImportError, parse_numbers};

/// Joint motion type, as in URDF.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JointKind {
    Revolute,
    Continuous,
    Prismatic,
    Fixed,
    Floating,
    Planar,
}

impl JointKind {
    fn parse(s: &str) -> Result<Self, ImportError> {
        Ok(match s {
            "revolute" => JointKind::Revolute,
            "continuous" => JointKind::Continuous,
            "prismatic" => JointKind::Prismatic,
            "fixed" => JointKind::Fixed,
            "floating" => JointKind::Floating,
            "planar" => JointKind::Planar,
            other => {
                return Err(ImportError::Invalid(format!(
                    "unknown joint type '{other}'"
                )));
            }
        })
    }
}

/// A joint connecting a parent link to a child link. `origin` is the child frame's pose in the
/// parent frame: translation `xyz` and roll-pitch-yaw `rpy` in radians.
#[derive(Debug, Clone, PartialEq)]
pub struct Joint {
    pub name: String,
    pub kind: JointKind,
    pub parent: String,
    pub child: String,
    pub xyz: [f64; 3],
    pub rpy: [f64; 3],
    pub axis: [f64; 3],
}

/// A validated robot: one root link, every other link reachable through exactly one joint.
#[derive(Debug, Clone, PartialEq)]
pub struct Robot {
    pub name: String,
    pub links: Vec<String>,
    pub joints: Vec<Joint>,
    pub root: String,
}

impl Robot {
    /// Joint whose child is `link`, if any. The root has none.
    pub fn parent_joint(&self, link: &str) -> Option<&Joint> {
        self.joints.iter().find(|j| j.child == link)
    }

    /// Links in a parent-before-child order (breadth-first from the root).
    pub fn topological_order(&self) -> Vec<&str> {
        let mut children: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
        for j in &self.joints {
            children
                .entry(j.parent.as_str())
                .or_default()
                .push(j.child.as_str());
        }
        let mut order = vec![self.root.as_str()];
        let mut i = 0;
        while i < order.len() {
            if let Some(kids) = children.get(order[i]) {
                order.extend(kids.iter().copied());
            }
            i += 1;
        }
        order
    }
}

pub fn parse_urdf(text: &str) -> Result<Robot, ImportError> {
    let root = xml::parse(text)?;
    if root.name != "robot" {
        return Err(ImportError::Invalid(format!(
            "root element is <{}>, expected <robot>",
            root.name
        )));
    }
    let name = root
        .attr("name")
        .ok_or_else(|| ImportError::Invalid("<robot> has no name".into()))?
        .to_string();

    let mut links = Vec::new();
    let mut seen = BTreeSet::new();
    for l in root.children_named("link") {
        let n = l
            .attr("name")
            .ok_or_else(|| ImportError::Invalid("<link> without name".into()))?;
        if !seen.insert(n.to_string()) {
            return Err(ImportError::Invalid(format!("duplicate link '{n}'")));
        }
        links.push(n.to_string());
    }

    let mut joints = Vec::new();
    for j in root.children_named("joint") {
        joints.push(parse_joint(j)?);
    }

    for j in &joints {
        if !seen.contains(&j.parent) {
            return Err(ImportError::Invalid(format!(
                "joint '{}' parent '{}' is not a link",
                j.name, j.parent
            )));
        }
        if !seen.contains(&j.child) {
            return Err(ImportError::Invalid(format!(
                "joint '{}' child '{}' is not a link",
                j.name, j.child
            )));
        }
        if j.parent == j.child {
            return Err(ImportError::Invalid(format!(
                "joint '{}' connects a link to itself",
                j.name
            )));
        }
    }

    let mut child_count: BTreeMap<&str, usize> = BTreeMap::new();
    for j in &joints {
        *child_count.entry(j.child.as_str()).or_default() += 1;
    }
    if let Some((link, _)) = child_count.iter().find(|(_, c)| **c > 1) {
        return Err(ImportError::Invalid(format!(
            "link '{link}' has more than one parent joint"
        )));
    }
    let roots: Vec<&String> = links
        .iter()
        .filter(|l| !child_count.contains_key(l.as_str()))
        .collect();
    let root_link = match roots.as_slice() {
        [one] => (*one).clone(),
        [] => {
            return Err(ImportError::Invalid(
                "robot has no root link (cycle detected)".into(),
            ));
        }
        many => {
            return Err(ImportError::Invalid(format!(
                "robot has {} root links ({}); expected one",
                many.len(),
                many.iter()
                    .map(|s| s.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            )));
        }
    };

    let robot = Robot {
        name,
        links,
        joints,
        root: root_link,
    };
    if robot.topological_order().len() != robot.links.len() {
        return Err(ImportError::Invalid(
            "some links are not reachable from the root".into(),
        ));
    }
    Ok(robot)
}

fn parse_joint(j: &Element) -> Result<Joint, ImportError> {
    let name = j
        .attr("name")
        .ok_or_else(|| ImportError::Invalid("<joint> without name".into()))?
        .to_string();
    let kind = JointKind::parse(
        j.attr("type")
            .ok_or_else(|| ImportError::Invalid(format!("joint '{name}' has no type")))?,
    )?;
    let parent = j
        .child("parent")
        .and_then(|p| p.attr("link"))
        .ok_or_else(|| ImportError::Invalid(format!("joint '{name}' has no <parent link=...>")))?
        .to_string();
    let child = j
        .child("child")
        .and_then(|c| c.attr("link"))
        .ok_or_else(|| ImportError::Invalid(format!("joint '{name}' has no <child link=...>")))?
        .to_string();
    let (xyz, rpy) = match j.child("origin") {
        Some(o) => (
            vec3(o.attr("xyz"), &format!("joint '{name}' origin xyz"))?,
            vec3(o.attr("rpy"), &format!("joint '{name}' origin rpy"))?,
        ),
        None => ([0.0; 3], [0.0; 3]),
    };
    let axis = match j.child("axis").and_then(|a| a.attr("xyz")) {
        Some(t) => vec3(Some(t), &format!("joint '{name}' axis"))?,
        None => [1.0, 0.0, 0.0],
    };
    Ok(Joint {
        name,
        kind,
        parent,
        child,
        xyz,
        rpy,
        axis,
    })
}

fn vec3(text: Option<&str>, what: &str) -> Result<[f64; 3], ImportError> {
    match text {
        None => Ok([0.0; 3]),
        Some(t) => {
            let v = parse_numbers(t, 3, what)?;
            Ok([v[0], v[1], v[2]])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ARM: &str = r#"<?xml version="1.0"?>
<robot name="arm">
  <link name="base"/>
  <link name="shoulder"/>
  <link name="elbow"/>
  <joint name="shoulder_joint" type="revolute">
    <parent link="base"/><child link="shoulder"/>
    <origin xyz="0 0 0.3" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
  </joint>
  <joint name="elbow_joint" type="continuous">
    <parent link="shoulder"/><child link="elbow"/>
    <origin xyz="0.5 0 0" rpy="0 1.57 0"/>
  </joint>
</robot>"#;

    #[test]
    fn parses_arm_and_orders_links() {
        let r = parse_urdf(ARM).unwrap();
        assert_eq!(r.name, "arm");
        assert_eq!(r.root, "base");
        assert_eq!(r.topological_order(), vec!["base", "shoulder", "elbow"]);
        let j = r.parent_joint("elbow").unwrap();
        assert_eq!(j.kind, JointKind::Continuous);
        assert_eq!(j.xyz, [0.5, 0.0, 0.0]);
        assert_eq!(j.axis, [1.0, 0.0, 0.0]);
        assert_eq!(r.parent_joint("shoulder").unwrap().axis, [0.0, 0.0, 1.0]);
    }

    #[test]
    fn rejects_dangling_references() {
        let bad = ARM.replace(r#"<child link="elbow"/>"#, r#"<child link="wrist"/>"#);
        assert!(matches!(parse_urdf(&bad), Err(ImportError::Invalid(m)) if m.contains("wrist")));
    }

    #[test]
    fn rejects_two_parents_and_cycles() {
        let two_parents = ARM.replace(
            "</robot>",
            r#"<joint name="extra" type="fixed"><parent link="base"/><child link="elbow"/></joint></robot>"#,
        );
        assert!(parse_urdf(&two_parents).is_err());
        let cycle = r#"<robot name="c"><link name="a"/><link name="b"/>
            <joint name="x" type="fixed"><parent link="a"/><child link="b"/></joint>
            <joint name="y" type="fixed"><parent link="b"/><child link="a"/></joint></robot>"#;
        assert!(parse_urdf(cycle).is_err());
    }

    #[test]
    fn rejects_unknown_joint_type_and_bad_numbers() {
        let bad_type = ARM.replace(r#"type="continuous""#, r#"type="wobbly""#);
        assert!(parse_urdf(&bad_type).is_err());
        let bad_xyz = ARM.replace(r#"xyz="0.5 0 0""#, r#"xyz="0.5 zero 0""#);
        assert!(parse_urdf(&bad_xyz).is_err());
    }
}
