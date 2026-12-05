// SPDX-License-Identifier: MIT OR Apache-2.0
//! Small XML subset parser: elements, attributes, nesting. Skips declarations, comments,
//! doctypes, and text content. Enough for URDF; not a general XML implementation (no namespaces,
//! no entity expansion beyond the five predefined entities).

use std::collections::BTreeMap;

use crate::ImportError;

#[derive(Debug, Clone, PartialEq)]
pub struct Element {
    pub name: String,
    pub attrs: BTreeMap<String, String>,
    pub children: Vec<Element>,
}

impl Element {
    pub fn attr(&self, key: &str) -> Option<&str> {
        self.attrs.get(key).map(String::as_str)
    }

    pub fn children_named<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a Element> + 'a {
        self.children.iter().filter(move |c| c.name == name)
    }

    pub fn child(&self, name: &str) -> Option<&Element> {
        self.children.iter().find(|c| c.name == name)
    }
}

fn unescape(s: &str) -> String {
    s.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

/// Parse a document and return its root element.
pub fn parse(text: &str) -> Result<Element, ImportError> {
    let bytes = text.as_bytes();
    let mut i = 0;
    let mut stack: Vec<Element> = Vec::new();
    let mut root: Option<Element> = None;

    while i < bytes.len() {
        if bytes[i] != b'<' {
            i += 1;
            continue;
        }
        let rest = &text[i..];
        if rest.starts_with("<?") || rest.starts_with("<!") {
            if rest.starts_with("<!--") {
                let end = rest
                    .find("-->")
                    .ok_or_else(|| ImportError::Parse("unterminated comment".into()))?;
                i += end + 3;
            } else {
                let end = rest
                    .find('>')
                    .ok_or_else(|| ImportError::Parse("unterminated declaration".into()))?;
                i += end + 1;
            }
            continue;
        }
        let end = rest
            .find('>')
            .ok_or_else(|| ImportError::Parse(format!("unterminated tag at byte {i}")))?;
        let inner = &rest[1..end];
        i += end + 1;

        if let Some(name) = inner.strip_prefix('/') {
            let name = name.trim();
            let el = stack.pop().ok_or_else(|| {
                ImportError::Parse(format!("closing </{name}> without opening tag"))
            })?;
            if el.name != name {
                return Err(ImportError::Parse(format!(
                    "mismatched </{name}>, expected </{}>",
                    el.name
                )));
            }
            match stack.last_mut() {
                Some(parent) => parent.children.push(el),
                None => {
                    if root.is_some() {
                        return Err(ImportError::Parse("multiple root elements".into()));
                    }
                    root = Some(el);
                }
            }
            continue;
        }

        let self_closing = inner.ends_with('/');
        let inner = inner.trim_end_matches('/').trim();
        let (name, attr_text) = match inner.find(char::is_whitespace) {
            Some(p) => (&inner[..p], &inner[p..]),
            None => (inner, ""),
        };
        if name.is_empty() {
            return Err(ImportError::Parse(format!("empty tag name at byte {i}")));
        }
        let attrs = parse_attrs(attr_text)?;
        let el = Element {
            name: name.to_string(),
            attrs,
            children: Vec::new(),
        };
        if self_closing {
            match stack.last_mut() {
                Some(parent) => parent.children.push(el),
                None => {
                    if root.is_some() {
                        return Err(ImportError::Parse("multiple root elements".into()));
                    }
                    root = Some(el);
                }
            }
        } else {
            stack.push(el);
        }
    }

    if let Some(open) = stack.last() {
        return Err(ImportError::Parse(format!(
            "unclosed element <{}>",
            open.name
        )));
    }
    root.ok_or_else(|| ImportError::Parse("document has no root element".into()))
}

fn parse_attrs(mut s: &str) -> Result<BTreeMap<String, String>, ImportError> {
    let mut out = BTreeMap::new();
    loop {
        s = s.trim_start();
        if s.is_empty() {
            break;
        }
        let eq = s
            .find('=')
            .ok_or_else(|| ImportError::Parse(format!("attribute without '=': '{s}'")))?;
        let key = s[..eq].trim().to_string();
        let after = s[eq + 1..].trim_start();
        let quote = after
            .chars()
            .next()
            .ok_or_else(|| ImportError::Parse("missing attribute value".into()))?;
        if quote != '"' && quote != '\'' {
            return Err(ImportError::Parse(format!(
                "attribute '{key}' value must be quoted"
            )));
        }
        let close = after[1..].find(quote).ok_or_else(|| {
            ImportError::Parse(format!("unterminated value for attribute '{key}'"))
        })?;
        let value = unescape(&after[1..1 + close]);
        if out.insert(key.clone(), value).is_some() {
            return Err(ImportError::Parse(format!("duplicate attribute '{key}'")));
        }
        s = &after[close + 2..];
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_nested_elements_and_skips_noise() {
        let doc = r#"<?xml version="1.0"?>
<!-- comment -->
<robot name="arm &amp; co">
  <link name='base'/>
  <joint name="j1"><origin xyz="0 0 1"/></joint>
</robot>"#;
        let root = parse(doc).unwrap();
        assert_eq!(root.name, "robot");
        assert_eq!(root.attr("name"), Some("arm & co"));
        assert_eq!(root.children.len(), 2);
        assert_eq!(
            root.child("joint")
                .unwrap()
                .child("origin")
                .unwrap()
                .attr("xyz"),
            Some("0 0 1")
        );
    }

    #[test]
    fn rejects_malformed_documents() {
        assert!(parse("<a><b></a>").is_err());
        assert!(parse("<a>").is_err());
        assert!(parse("<a x=1/>").is_err());
        assert!(parse("<a/><b/>").is_err());
        assert!(parse("").is_err());
        assert!(parse(r#"<a x="1" x="2"/>"#).is_err());
    }
}
