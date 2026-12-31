//! Native Cargo workspace layer boundary enforcement tests.
//!
//! Parses `cargo metadata --no-deps --format-version 1` with `serde_json`
//! and verifies that every workspace crate obeys the
//! L0 -> L1 -> L2 -> L3 architectural layering rules, including in its
//! dev- and build-dependencies.

use std::collections::BTreeSet;
use std::process::Command;

use serde_json::Value;

/// L1 child-process runner reserved for the isolation plugins.
const PROCESS_CRATE: &str = "triage-process";

type TestResult = Result<(), Box<dyn std::error::Error>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Layer {
    L0,
    L1,
    L2,
    L3,
}

impl Layer {
    const fn as_str(self) -> &'static str {
        match self {
            Self::L0 => "L0",
            Self::L1 => "L1",
            Self::L2 => "L2",
            Self::L3 => "L3",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DepKind {
    Normal,
    Dev,
    Build,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DepSpec {
    name: String,
    kind: DepKind,
    has_external_source: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PackageSpec {
    name: String,
    deps: Vec<DepSpec>,
}

fn classify_package(name: &str) -> Option<Layer> {
    match name {
        "triage-proto" => Some(Layer::L0),
        "triage-git" | "triage-llm" | "triage-runtime" | "corbits-core-sqlite" | PROCESS_CRATE => {
            Some(Layer::L1)
        }
        "triage-cli" => Some(Layer::L3),
        _ if name
            .strip_prefix("plugin-")
            .is_some_and(|rest| !rest.is_empty()) =>
        {
            Some(Layer::L2)
        }
        _ => None,
    }
}

fn is_isolation_plugin(pkg_name: &str) -> bool {
    pkg_name.starts_with("plugin-isolation-")
}

fn is_allowed_external_dep(layer: Layer, pkg_name: &str, dep_name: &str) -> bool {
    match layer {
        Layer::L0 => matches!(dep_name, "serde" | "serde_json" | "sha2" | "thiserror"),
        Layer::L1 => {
            matches!(dep_name, "serde" | "serde_json" | "thiserror")
                || (pkg_name == "triage-llm" && matches!(dep_name, "ureq" | "base64"))
                || (pkg_name == "corbits-core-sqlite"
                    && matches!(dep_name, "rusqlite" | "corbits-core" | "tokio"))
                || (matches!(pkg_name, "triage-runtime" | "triage-llm")
                    && matches!(dep_name, "corbits-core" | "tokio"))
        }
        Layer::L2 if is_isolation_plugin(pkg_name) => false,
        Layer::L2 => {
            matches!(dep_name, "serde" | "serde_json" | "thiserror")
                || (pkg_name == "plugin-dep-delta" && matches!(dep_name, "toml" | "semver"))
                || (pkg_name == "plugin-code-graph"
                    && (dep_name == "tree-sitter" || dep_name.starts_with("tree-sitter-")))
        }
        Layer::L3 => matches!(
            dep_name,
            "base64" | "corbits-core" | "tokio" | "clap" | "serde" | "serde_json" | "thiserror"
        ),
    }
}

fn parse_dep_kind(val: Option<&Value>) -> Result<DepKind, String> {
    match val {
        None | Some(Value::Null) => Ok(DepKind::Normal),
        Some(other) => match other
            .as_str()
            .ok_or_else(|| "expected JSON string for Cargo dependency kind".to_owned())?
        {
            "dev" => Ok(DepKind::Dev),
            "build" => Ok(DepKind::Build),
            unknown => Err(format!("unexpected Cargo dependency kind '{unknown}'")),
        },
    }
}

fn parse_cargo_metadata(raw_json: &str) -> Result<Vec<PackageSpec>, String> {
    let root: Value = serde_json::from_str(raw_json)
        .map_err(|err| format!("invalid cargo metadata JSON: {err}"))?;
    let root_obj = root
        .as_object()
        .ok_or_else(|| "cargo metadata root must be an object".to_owned())?;
    let packages_val = root_obj
        .get("packages")
        .ok_or_else(|| "cargo metadata missing 'packages' field".to_owned())?;
    let package_items = packages_val
        .as_array()
        .ok_or_else(|| "cargo metadata 'packages' must be an array".to_owned())?;

    let mut packages = Vec::with_capacity(package_items.len());
    for item in package_items {
        let pkg_obj = item
            .as_object()
            .ok_or_else(|| "package entry must be an object".to_owned())?;
        let name = pkg_obj
            .get("name")
            .ok_or_else(|| "package entry missing 'name'".to_owned())?
            .as_str()
            .ok_or_else(|| "package 'name' must be a string".to_owned())?
            .to_owned();
        let deps_val = pkg_obj
            .get("dependencies")
            .ok_or_else(|| format!("package '{name}' missing 'dependencies'"))?;
        let dep_items = deps_val
            .as_array()
            .ok_or_else(|| format!("package '{name}' 'dependencies' must be an array"))?;

        let mut deps = Vec::with_capacity(dep_items.len());
        for dep_val in dep_items {
            let dep_obj = dep_val
                .as_object()
                .ok_or_else(|| format!("dependency entry in '{name}' must be an object"))?;
            let dep_name = dep_obj
                .get("name")
                .ok_or_else(|| format!("dependency entry in '{name}' missing 'name'"))?
                .as_str()
                .ok_or_else(|| format!("dependency 'name' in '{name}' must be a string"))?
                .to_owned();
            let kind = parse_dep_kind(dep_obj.get("kind"))?;
            let has_external_source = dep_obj.get("source").is_some_and(|v| !v.is_null());
            deps.push(DepSpec {
                name: dep_name,
                kind,
                has_external_source,
            });
        }
        packages.push(PackageSpec { name, deps });
    }
    Ok(packages)
}

fn validate_linked_dep(
    pkg_name: &str,
    pkg_layer: Layer,
    dep: &DepSpec,
    workspace_names: &BTreeSet<&str>,
) -> Option<String> {
    let is_workspace_dep = !dep.has_external_source && workspace_names.contains(dep.name.as_str());

    if !is_workspace_dep {
        if is_allowed_external_dep(pkg_layer, pkg_name, &dep.name) {
            return None;
        }
        return Some(format!(
            "{} crate '{pkg_name}' has non-allowlisted external dependency '{}'",
            pkg_layer.as_str(),
            dep.name
        ));
    }

    if dep.name == PROCESS_CRATE && !is_isolation_plugin(pkg_name) {
        return Some(format!(
            "{} crate '{pkg_name}' may not depend on '{PROCESS_CRATE}'; only isolation plugins run child processes through it",
            pkg_layer.as_str()
        ));
    }

    match pkg_layer {
        Layer::L0 => Some(format!(
            "L0 crate '{pkg_name}' must have zero workspace dependencies, found '{}'",
            dep.name
        )),
        Layer::L1 => match classify_package(&dep.name) {
            Some(Layer::L0) => None,
            Some(other) => Some(format!(
                "L1 crate '{pkg_name}' may only depend on L0, found {} crate '{}'",
                other.as_str(),
                dep.name
            )),
            None => Some(format!(
                "L1 crate '{pkg_name}' depends on unclassified workspace crate '{}'",
                dep.name
            )),
        },
        Layer::L2 if is_isolation_plugin(pkg_name) => match classify_package(&dep.name) {
            Some(Layer::L0) => None,
            Some(Layer::L1) if dep.name == PROCESS_CRATE => None,
            Some(other) => Some(format!(
                "L2 isolation crate '{pkg_name}' may only depend on L0 or '{PROCESS_CRATE}', found {} crate '{}'",
                other.as_str(),
                dep.name
            )),
            None => Some(format!(
                "L2 isolation crate '{pkg_name}' depends on unclassified workspace crate '{}'",
                dep.name
            )),
        },
        Layer::L2 => match classify_package(&dep.name) {
            Some(Layer::L0 | Layer::L1) => None,
            Some(other) => Some(format!(
                "L2 crate '{pkg_name}' may only depend on L0 or L1, found {} crate '{}'",
                other.as_str(),
                dep.name
            )),
            None => Some(format!(
                "L2 crate '{pkg_name}' depends on unclassified workspace crate '{}'",
                dep.name
            )),
        },
        Layer::L3 => match classify_package(&dep.name) {
            Some(Layer::L0 | Layer::L1 | Layer::L2) => None,
            Some(other) => Some(format!(
                "L3 crate '{pkg_name}' may only depend on L0, L1, or L2, found {} crate '{}'",
                other.as_str(),
                dep.name
            )),
            None => Some(format!(
                "L3 crate '{pkg_name}' depends on unclassified workspace crate '{}'",
                dep.name
            )),
        },
    }
}

/// Tests may reach sideways to sibling crates, but never up a layer.
fn validate_dev_dep(
    pkg_name: &str,
    pkg_layer: Layer,
    dep: &DepSpec,
    workspace_names: &BTreeSet<&str>,
) -> Option<String> {
    if dep.has_external_source || !workspace_names.contains(dep.name.as_str()) {
        return None;
    }
    classify_package(&dep.name)
        .filter(|dep_layer| *dep_layer > pkg_layer)
        .map(|dep_layer| {
            format!(
                "{} crate '{pkg_name}' has a dev-dependency on higher {} crate '{}'",
                pkg_layer.as_str(),
                dep_layer.as_str(),
                dep.name
            )
        })
}

fn validate_workspace_boundaries(packages: &[PackageSpec]) -> Vec<String> {
    let mut violations = Vec::new();
    if packages.is_empty() {
        violations.push("workspace metadata returned zero packages".to_owned());
        return violations;
    }

    let workspace_names: BTreeSet<&str> = packages.iter().map(|pkg| pkg.name.as_str()).collect();

    for pkg in packages {
        let Some(layer) = classify_package(&pkg.name) else {
            violations.push(format!(
                "unclassified workspace crate '{}': classify it in workspace_boundaries.rs",
                pkg.name
            ));
            continue;
        };

        for dep in &pkg.deps {
            violations.extend(match dep.kind {
                DepKind::Normal | DepKind::Build => {
                    validate_linked_dep(&pkg.name, layer, dep, &workspace_names)
                }
                DepKind::Dev => validate_dev_dep(&pkg.name, layer, dep, &workspace_names),
            });
        }
    }

    violations
}

fn pkg(name: &str, deps: Vec<DepSpec>) -> PackageSpec {
    PackageSpec {
        name: name.to_owned(),
        deps,
    }
}

fn workspace_dep(name: &str) -> DepSpec {
    DepSpec {
        name: name.to_owned(),
        kind: DepKind::Normal,
        has_external_source: false,
    }
}

fn external_dep(name: &str) -> DepSpec {
    DepSpec {
        name: name.to_owned(),
        kind: DepKind::Normal,
        has_external_source: true,
    }
}

fn dev_dep(name: &str) -> DepSpec {
    DepSpec {
        name: name.to_owned(),
        kind: DepKind::Dev,
        has_external_source: false,
    }
}

#[test]
fn workspace_crates_obey_layer_boundaries() -> TestResult {
    let output = Command::new(env!("CARGO"))
        .args(["metadata", "--no-deps", "--format-version", "1"])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()?;
    if !output.status.success() {
        return Err(format!(
            "cargo metadata failed with status {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        )
        .into());
    }

    let stdout = String::from_utf8(output.stdout)?;
    let packages = parse_cargo_metadata(&stdout)?;
    let readme = include_str!("../../../README.md");
    for pkg in &packages {
        let layer = classify_package(&pkg.name).map_or("unclassified", Layer::as_str);
        assert!(
            readme.lines().any(|line| {
                line.contains(&format!("── {}/", pkg.name)) && line.contains(&format!(" {layer}: "))
            }),
            "README workspace map must list '{}' as {layer}",
            pkg.name
        );
    }

    let violations = validate_workspace_boundaries(&packages);
    if !violations.is_empty() {
        return Err(format!(
            "workspace layer boundary violations detected:\n- {}",
            violations.join("\n- ")
        )
        .into());
    }

    Ok(())
}

#[test]
fn boundary_validator_accepts_allowlisted_graph() {
    let valid = vec![
        pkg(
            "triage-proto",
            vec![
                external_dep("serde"),
                external_dep("serde_json"),
                external_dep("sha2"),
                external_dep("thiserror"),
            ],
        ),
        pkg(
            "triage-git",
            vec![
                workspace_dep("triage-proto"),
                external_dep("serde"),
                external_dep("thiserror"),
            ],
        ),
        pkg(
            "triage-llm",
            vec![
                workspace_dep("triage-proto"),
                external_dep("serde"),
                external_dep("serde_json"),
                external_dep("ureq"),
            ],
        ),
        pkg(
            "plugin-dep-delta",
            vec![
                workspace_dep("triage-proto"),
                workspace_dep("triage-git"),
                external_dep("toml"),
                external_dep("semver"),
            ],
        ),
        pkg(
            "plugin-code-graph",
            vec![
                workspace_dep("triage-proto"),
                workspace_dep("triage-git"),
                external_dep("tree-sitter"),
                external_dep("tree-sitter-rust"),
            ],
        ),
        pkg("triage-process", vec![workspace_dep("triage-proto")]),
        pkg(
            "plugin-isolation-seatbelt",
            vec![
                workspace_dep("triage-proto"),
                workspace_dep("triage-process"),
            ],
        ),
        pkg(
            "plugin-isolation-shell",
            vec![workspace_dep("triage-proto")],
        ),
        pkg(
            "plugin-review-pack",
            vec![
                workspace_dep("triage-proto"),
                workspace_dep("triage-git"),
                workspace_dep("triage-llm"),
                dev_dep("plugin-code-graph"),
            ],
        ),
        pkg(
            "triage-cli",
            vec![
                workspace_dep("triage-proto"),
                workspace_dep("triage-git"),
                workspace_dep("triage-llm"),
                workspace_dep("plugin-code-graph"),
                workspace_dep("plugin-isolation-seatbelt"),
                workspace_dep("plugin-isolation-shell"),
                workspace_dep("plugin-review-pack"),
                external_dep("clap"),
            ],
        ),
    ];
    let valid_violations = validate_workspace_boundaries(&valid);
    assert!(
        valid_violations.is_empty(),
        "valid layered graph must pass: {valid_violations:?}"
    );
}

#[test]
fn boundary_validator_rejects_synthetic_violations() {
    let l1_to_sibling_l1 = vec![
        pkg("triage-proto", Vec::new()),
        pkg(
            "triage-git",
            vec![workspace_dep("triage-proto"), workspace_dep("triage-llm")],
        ),
        pkg("triage-llm", vec![workspace_dep("triage-proto")]),
    ];
    let violations = validate_workspace_boundaries(&l1_to_sibling_l1);
    assert_eq!(violations.len(), 1);
    assert!(
        violations
            .first()
            .is_some_and(|msg| msg.contains("L1 crate 'triage-git'") && msg.contains("triage-llm"))
    );

    let l2_to_sibling_l2 = vec![
        pkg("plugin-git", Vec::new()),
        pkg("plugin-github", vec![workspace_dep("plugin-git")]),
    ];
    let violations = validate_workspace_boundaries(&l2_to_sibling_l2);
    assert_eq!(violations.len(), 1);
    assert!(
        violations.first().is_some_and(
            |msg| msg.contains("L2 crate 'plugin-github'") && msg.contains("plugin-git")
        )
    );

    let l0_to_unapproved_external = vec![pkg("triage-proto", vec![external_dep("tokio")])];
    let violations = validate_workspace_boundaries(&l0_to_unapproved_external);
    assert_eq!(violations.len(), 1);
    assert!(
        violations
            .first()
            .is_some_and(|msg| msg.contains("L0 crate 'triage-proto'") && msg.contains("tokio"))
    );

    let l2_to_l3 = vec![
        pkg("triage-cli", Vec::new()),
        pkg("plugin-github", vec![workspace_dep("triage-cli")]),
    ];
    let violations = validate_workspace_boundaries(&l2_to_l3);
    assert_eq!(violations.len(), 1);
    assert!(
        violations.first().is_some_and(
            |msg| msg.contains("L2 crate 'plugin-github'") && msg.contains("triage-cli")
        )
    );

    let isolation_violations = vec![
        pkg("triage-proto", Vec::new()),
        pkg("triage-git", vec![workspace_dep("triage-proto")]),
        pkg(
            "plugin-isolation-seatbelt",
            vec![
                workspace_dep("triage-proto"),
                workspace_dep("triage-git"),
                external_dep("serde"),
            ],
        ),
        pkg(
            "plugin-isolation-shell",
            vec![
                workspace_dep("triage-proto"),
                workspace_dep("plugin-isolation-seatbelt"),
            ],
        ),
    ];
    let violations = validate_workspace_boundaries(&isolation_violations);
    assert_eq!(violations.len(), 3);
    assert!(violations.iter().any(|msg| {
        msg.contains("L2 isolation crate 'plugin-isolation-seatbelt'") && msg.contains("triage-git")
    }));
    assert!(violations.iter().any(|msg| {
        msg.contains("L2 crate 'plugin-isolation-seatbelt'") && msg.contains("serde")
    }));
    assert!(violations.iter().any(|msg| {
        msg.contains("L2 isolation crate 'plugin-isolation-shell'")
            && msg.contains("plugin-isolation-seatbelt")
    }));

    let unclassified_and_external = vec![
        pkg("mystery-crate", Vec::new()),
        pkg("plugin-github", vec![external_dep("reqwest")]),
        pkg("plugin-github", vec![external_dep("toml")]),
        pkg("triage-cli", vec![external_dep("anyhow")]),
    ];
    let violations = validate_workspace_boundaries(&unclassified_and_external);
    assert_eq!(violations.len(), 4);
    assert!(violations.iter().any(|msg| msg.contains("mystery-crate")));
    assert!(violations.iter().any(|msg| msg.contains("reqwest")));
    assert!(violations.iter().any(|msg| msg.contains("toml")));
    assert!(violations.iter().any(|msg| msg.contains("anyhow")));
}

#[test]
fn boundary_validator_covers_dev_build_and_process_dependencies() {
    let graph = |deps| {
        vec![
            pkg("triage-proto", Vec::new()),
            pkg("triage-process", Vec::new()),
            pkg("plugin-git", Vec::new()),
            pkg("triage-git", deps),
        ]
    };
    let rejects = |deps, expected: &str| {
        let violations = validate_workspace_boundaries(&graph(deps));
        assert!(
            matches!(violations.as_slice(), [only] if only.contains(expected)),
            "expected one violation containing {expected:?}, got {violations:?}"
        );
    };

    rejects(vec![dev_dep("plugin-git")], "higher L2 crate 'plugin-git'");
    rejects(
        vec![DepSpec {
            kind: DepKind::Build,
            ..workspace_dep("plugin-git")
        }],
        "found L2 crate 'plugin-git'",
    );
    rejects(
        vec![workspace_dep("triage-process")],
        "only isolation plugins",
    );
    assert!(validate_workspace_boundaries(&graph(vec![dev_dep("triage-process")])).is_empty());
}
