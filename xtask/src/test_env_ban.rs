//! `lint-test-env`: no test reads, sets or passes on an environment variable.
//!
//! # Why
//!
//! Franklin, 2026-12-09: "Permanently ban use of env var in tests." The
//! environment is global, untyped and inherited by every child process. That
//! day a CI wrapper's environment (a dead proxy, a redirected cache
//! directory) reached code it was never aimed at and turned CI red twice,
//! and tests were configuring the program under test through variables that
//! production code then read with a silent default when unset. Tests build
//! typed configuration and pass typed doubles instead; see the workspace
//! test rubric, "Banned in tests: state, platforms and the environment".
//!
//! # What counts as test code
//!
//! - every `.rs` file [`is_test_path`] classifies as a test file (a `tests/`
//!   directory, `tests.rs`, `*_tests.rs`, `test_*.rs`);
//! - every item carrying `#[cfg(test)]` (alone or inside `all(...)`), and
//!   every function carrying a `#[test]`-style attribute (`#[test]`,
//!   `#[tokio::test]`, `#[rstest]`, any path ending in `test`);
//! - every file a `#[cfg(test)] mod name;` declaration loads, and the files
//!   its own `mod` declarations load in turn.
//!
//! Files are parsed with `syn`, and the whole token stream of each test item
//! is searched, so a use inside a macro (`assert!(std::env::var(..))`) counts
//! too. Comments and string literals are not tokens and so never match.
//!
//! # What counts as a use
//!
//! - `env::var`, `env::var_os`, `env::vars`, `env::vars_os`, `env::set_var`,
//!   `env::remove_var`, by any path (`std::env::var` matches on its tail);
//! - importing those names (`use std::env::{var, set_var}`) or renaming the
//!   module (`use std::env as e`), so a test cannot dodge the first rule by
//!   spelling;
//! - setting a child's environment: a method call `.env(`, `.envs(`,
//!   `.env_remove(` or `.env_clear(`.
//!
//! Not a use: `env!(..)` and `option_env!(..)`, which are constants fixed at
//! compile time (`env!("CARGO_MANIFEST_DIR")` locates the crate's fixtures);
//! nothing at run time can change them.
//!
//! # The baseline only shrinks
//!
//! Uses that existed when the ban was made are listed, per file with their
//! count, in `test-env-baseline.tsv`. The check fails on a file not listed,
//! on a count above its entry, and on an entry above the file's count (the
//! commit that removes a use also lowers its entry: run with `--shrink`).
//! `--shrink` refuses to raise any entry; `--init` wrote the first baseline
//! and refuses to run again once it holds an entry. The `.py` entries in the same file
//! belong to `scripts/check_test_env.py`, which applies the same rule to the
//! Python tests; this command leaves them alone.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use proc_macro2::{Delimiter, TokenStream, TokenTree};
use quote::ToTokens;

use crate::rust_scan::{is_test_path, rust_scan_roots, walkdir};

/// The baseline, at the repository root beside `test-rubric-baseline.tsv`.
const BASELINE: &str = "test-env-baseline.tsv";

/// The `std::env` functions that read or change a variable.
const ENV_FUNCTIONS: &[&str] = &["var", "var_os", "vars", "vars_os", "set_var", "remove_var"];

/// The `std::process::Command` methods that set a child's environment.
const COMMAND_ENV_METHODS: &[&str] = &["env", "envs", "env_remove", "env_clear"];

/// What this run is asked to do.
#[derive(Clone, Copy)]
enum Mode {
    /// Fail on any use beyond the baseline, and on a stale entry.
    Check,
    /// Lower every entry to the file's current count; refuse to raise one.
    Shrink,
    /// Record today's uses as the starting baseline. Refused once the
    /// baseline holds any Rust entry, so it cannot be used to raise one.
    Init,
}

/// One use of the environment in test code.
struct Offence {
    /// 1-based line of the first token of the use.
    line: usize,
    /// What was found, for the message.
    what: String,
}

/// A repository-relative path, always written with `/`, which is how the
/// baseline names files on every platform.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct RepoPath(String);

impl RepoPath {
    fn of(root: &Path, path: &Path) -> Result<Self, String> {
        let relative = path
            .strip_prefix(root)
            .map_err(|_| format!("{} is outside {}", path.display(), root.display()))?;
        let parts: Vec<&str> = relative
            .components()
            .map(|part| {
                part.as_os_str()
                    .to_str()
                    .ok_or_else(|| format!("{} is not UTF-8", path.display()))
            })
            .collect::<Result<_, _>>()?;
        Ok(Self(parts.join("/")))
    }
}

/// Entry point: `xtask lint-test-env [--shrink]`.
pub fn run(root: &Path, args: Vec<String>) -> Result<(), Box<dyn std::error::Error>> {
    let mode = match args.as_slice() {
        [] => Mode::Check,
        [flag] if flag == "--shrink" => Mode::Shrink,
        [flag] if flag == "--init" => Mode::Init,
        _ => return Err("usage: xtask lint-test-env [--shrink | --init]".into()),
    };
    let found = scan(root)?;
    let baseline_path = root.join(BASELINE);
    let baseline = read_baseline(&baseline_path)?;
    match mode {
        Mode::Check => check(&found, &baseline),
        Mode::Shrink => shrink(&found, &baseline, &baseline_path),
        Mode::Init if baseline.is_empty() => write_baseline(&found, &baseline_path),
        Mode::Init => Err(
            "lint-test-env --init: the baseline already has Rust entries; it only shrinks".into(),
        ),
    }
}

/// Every test-code use of the environment in the workspace's Rust files, by file.
fn scan(root: &Path) -> Result<BTreeMap<RepoPath, Vec<Offence>>, String> {
    let mut files: Vec<PathBuf> = rust_scan_roots(root)
        .iter()
        .flat_map(|dir| walkdir(dir))
        .collect();
    files.sort();
    // Files a `#[cfg(test)] mod x;` loads are test code wherever they sit.
    let mut whole_test_files: BTreeSet<PathBuf> = BTreeSet::new();
    let mut parsed: BTreeMap<PathBuf, syn::File> = BTreeMap::new();
    for path in &files {
        let text = std::fs::read_to_string(path)
            .map_err(|error| format!("{}: {error}", path.display()))?;
        let file = syn::parse_file(&text)
            .map_err(|error| format!("{}: cannot parse: {error}", path.display()))?;
        collect_test_module_files(path, &file.items, &mut whole_test_files)?;
        parsed.insert(path.clone(), file);
    }
    // A test module file's own `mod` declarations are test code too.
    let mut pending: Vec<PathBuf> = whole_test_files.iter().cloned().collect();
    while let Some(path) = pending.pop() {
        let Some(file) = parsed.get(&path) else {
            return Err(format!(
                "{}: loaded by a #[cfg(test)] mod but not under a scanned root",
                path.display()
            ));
        };
        for child in declared_module_files(&path, &file.items)? {
            if whole_test_files.insert(child.clone()) {
                pending.push(child);
            }
        }
    }

    let mut found = BTreeMap::new();
    for (path, file) in &parsed {
        let repo_path = RepoPath::of(root, path)?;
        let streams: Vec<TokenStream> =
            if is_test_path(&repo_path.0) || whole_test_files.contains(path) {
                vec![file.to_token_stream()]
            } else {
                let mut streams = Vec::new();
                collect_test_items(&file.items, &mut streams);
                streams
            };
        let mut offences = Vec::new();
        for stream in streams {
            find_uses(stream, &mut offences);
        }
        if !offences.is_empty() {
            offences.sort_by_key(|offence| offence.line);
            found.insert(repo_path, offences);
        }
    }
    Ok(found)
}

/// Whether an attribute list marks its item as test-only.
fn is_test_only(attrs: &[syn::Attribute]) -> bool {
    attrs.iter().any(|attr| {
        let path = attr.path();
        if path.is_ident("cfg") {
            // `cfg(test)` or `cfg(all(test, ...))`: any `test` ident inside.
            // `cfg(not(test))` is production code and must not count.
            return attr
                .meta
                .require_list()
                .map(|list| cfg_names_test(list.tokens.clone()))
                .unwrap_or(false);
        }
        // `#[test]`, `#[tokio::test]`, `#[rstest]`: the last segment ends in `test`.
        path.segments
            .last()
            .is_some_and(|segment| segment.ident.to_string().ends_with("test"))
    })
}

/// Whether a `cfg(...)` predicate requires `test`, outside any `not(...)`.
fn cfg_names_test(tokens: TokenStream) -> bool {
    let trees: Vec<TokenTree> = tokens.into_iter().collect();
    trees.iter().enumerate().any(|(index, tree)| match tree {
        TokenTree::Ident(ident) if ident == "test" => true,
        TokenTree::Group(group) => {
            let negated = index
                .checked_sub(1)
                .and_then(|before| trees.get(before))
                .is_some_and(|before| matches!(before, TokenTree::Ident(ident) if ident == "not"));
            !negated && cfg_names_test(group.stream())
        }
        _ => false,
    })
}

/// The token streams of every test-only item, descending into modules that
/// are not themselves test-only.
fn collect_test_items(items: &[syn::Item], streams: &mut Vec<TokenStream>) {
    for item in items {
        let attrs = item_attrs(item);
        if is_test_only(attrs) {
            streams.push(item.to_token_stream());
            continue;
        }
        if let syn::Item::Mod(module) = item
            && let Some((_, content)) = &module.content
        {
            collect_test_items(content, streams);
        }
    }
}

/// The attributes of any item kind; an item kind without attributes has none.
fn item_attrs(item: &syn::Item) -> &[syn::Attribute] {
    match item {
        syn::Item::Const(item) => &item.attrs,
        syn::Item::Enum(item) => &item.attrs,
        syn::Item::ExternCrate(item) => &item.attrs,
        syn::Item::Fn(item) => &item.attrs,
        syn::Item::ForeignMod(item) => &item.attrs,
        syn::Item::Impl(item) => &item.attrs,
        syn::Item::Macro(item) => &item.attrs,
        syn::Item::Mod(item) => &item.attrs,
        syn::Item::Static(item) => &item.attrs,
        syn::Item::Struct(item) => &item.attrs,
        syn::Item::Trait(item) => &item.attrs,
        syn::Item::TraitAlias(item) => &item.attrs,
        syn::Item::Type(item) => &item.attrs,
        syn::Item::Union(item) => &item.attrs,
        syn::Item::Use(item) => &item.attrs,
        // `Verbatim` is token soup syn could not type; `Item` is non-exhaustive.
        _ => &[],
    }
}

/// Record the files that `#[cfg(test)] mod name;` declarations load, at any
/// depth of inline modules in `items`.
fn collect_test_module_files(
    path: &Path,
    items: &[syn::Item],
    out: &mut BTreeSet<PathBuf>,
) -> Result<(), String> {
    walk_mod_decls(&module_dir(path), items, &mut |decl, dir| {
        if is_test_only(&decl.attrs) {
            out.insert(resolve_module_file(path, dir, decl)?);
        }
        Ok(())
    })
}

/// Every file the out-of-line `mod name;` declarations in `items` load.
fn declared_module_files(path: &Path, items: &[syn::Item]) -> Result<Vec<PathBuf>, String> {
    let mut files = Vec::new();
    walk_mod_decls(&module_dir(path), items, &mut |decl, dir| {
        files.push(resolve_module_file(path, dir, decl)?);
        Ok(())
    })?;
    Ok(files)
}

/// Visit each out-of-line `mod name;`, with the directory its file lives in.
/// An inline `mod name { .. }` moves that directory down by its name.
fn walk_mod_decls(
    dir: &Path,
    items: &[syn::Item],
    visit: &mut dyn FnMut(&syn::ItemMod, &Path) -> Result<(), String>,
) -> Result<(), String> {
    for item in items {
        if let syn::Item::Mod(module) = item {
            match &module.content {
                None => visit(module, dir)?,
                Some((_, content)) => {
                    walk_mod_decls(&dir.join(module.ident.to_string()), content, visit)?;
                }
            }
        }
    }
    Ok(())
}

/// The directory a file's out-of-line modules live in: beside a `mod.rs`,
/// `lib.rs` or `main.rs`, and in a directory named after any other file.
fn module_dir(path: &Path) -> PathBuf {
    let parent = path.parent().unwrap_or(Path::new("")).to_path_buf();
    match path.file_name().and_then(|name| name.to_str()) {
        Some("mod.rs" | "lib.rs" | "main.rs") => parent,
        _ => parent.join(path.file_stem().unwrap_or_default()),
    }
}

/// The file a `mod name;` declaration loads: its `#[path]`, else `name.rs`
/// or `name/mod.rs` in `dir`. A declaration that names no file is an error,
/// never skipped: a test module the check cannot find is one it cannot check.
fn resolve_module_file(path: &Path, dir: &Path, decl: &syn::ItemMod) -> Result<PathBuf, String> {
    let explicit = decl.attrs.iter().find_map(|attr| match &attr.meta {
        syn::Meta::NameValue(pair) if pair.path.is_ident("path") => match &pair.value {
            syn::Expr::Lit(syn::ExprLit {
                lit: syn::Lit::Str(value),
                ..
            }) => Some(value.value()),
            _ => None,
        },
        _ => None,
    });
    let candidates = match explicit {
        Some(relative) => vec![path.parent().unwrap_or(Path::new("")).join(relative)],
        None => {
            let name = decl.ident.to_string();
            vec![
                dir.join(format!("{name}.rs")),
                dir.join(&name).join("mod.rs"),
            ]
        }
    };
    candidates
        .iter()
        .find(|candidate| candidate.is_file())
        .cloned()
        .ok_or_else(|| {
            format!(
                "{}: cannot find the file for `mod {};`",
                path.display(),
                decl.ident
            )
        })
}

/// Search a token stream, and every group inside it, for environment uses.
fn find_uses(stream: TokenStream, out: &mut Vec<Offence>) {
    let trees: Vec<TokenTree> = stream.into_iter().collect();
    for (index, tree) in trees.iter().enumerate() {
        match tree {
            TokenTree::Group(group) => find_uses(group.stream(), out),
            TokenTree::Ident(ident) if ident == "env" => {
                if let Some(what) = env_path_use(&trees[index + 1..]) {
                    out.push(Offence {
                        line: ident.span().start().line,
                        what,
                    });
                }
            }
            TokenTree::Punct(dot) if dot.as_char() == '.' => {
                if let (Some(TokenTree::Ident(method)), Some(TokenTree::Group(args))) =
                    (trees.get(index + 1), trees.get(index + 2))
                    && args.delimiter() == Delimiter::Parenthesis
                    && COMMAND_ENV_METHODS.iter().any(|name| method == name)
                {
                    out.push(Offence {
                        line: method.span().start().line,
                        what: format!(".{method}(..) sets a child process's environment"),
                    });
                }
            }
            _ => {}
        }
    }
}

/// What follows an `env` ident, if it is a use: `::var` and its kin, an
/// import group naming one of them, or a rename (`env as e`).
fn env_path_use(after: &[TokenTree]) -> Option<String> {
    match after {
        [TokenTree::Punct(first), TokenTree::Punct(second), next, ..]
            if first.as_char() == ':' && second.as_char() == ':' =>
        {
            match next {
                TokenTree::Ident(name) if ENV_FUNCTIONS.iter().any(|f| name == f) => {
                    Some(format!("env::{name}"))
                }
                TokenTree::Group(group) if group.delimiter() == Delimiter::Brace => {
                    group.stream().into_iter().find_map(|tree| match tree {
                        TokenTree::Ident(name) if ENV_FUNCTIONS.iter().any(|f| name == f) => {
                            Some(format!("imports env::{name}"))
                        }
                        _ => None,
                    })
                }
                _ => None,
            }
        }
        [TokenTree::Ident(word), ..] if word == "as" => {
            Some("renames std::env, which hides its uses from this check".to_owned())
        }
        _ => None,
    }
}

/// The baseline's Rust entries: path to allowed count. `.py` entries belong to
/// the Python checker and are skipped here.
fn read_baseline(path: &Path) -> Result<BTreeMap<RepoPath, usize>, String> {
    let text =
        std::fs::read_to_string(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let mut entries = BTreeMap::new();
    for (number, line) in text.lines().enumerate() {
        if line.starts_with('#') || line.is_empty() {
            continue;
        }
        let Some((file, count)) = line.split_once('\t') else {
            return Err(format!(
                "{BASELINE}:{}: expected <path>\\t<count>",
                number + 1
            ));
        };
        if !file.ends_with(".rs") {
            continue;
        }
        let count: usize = count
            .parse()
            .map_err(|_| format!("{BASELINE}:{}: count {count:?} is not a number", number + 1))?;
        entries.insert(RepoPath(file.to_owned()), count);
    }
    Ok(entries)
}

/// Fail on any use beyond the baseline and on any stale entry.
fn check(
    found: &BTreeMap<RepoPath, Vec<Offence>>,
    baseline: &BTreeMap<RepoPath, usize>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut failures = Vec::new();
    for (file, offences) in found {
        let allowed = baseline.get(file).copied().unwrap_or(0);
        if offences.len() > allowed {
            failures.push(format!(
                "{}: {} environment use(s) in test code, {allowed} grandfathered:",
                file.0,
                offences.len()
            ));
            for offence in offences {
                failures.push(format!("    {}:{}: {}", file.0, offence.line, offence.what));
            }
        }
    }
    for (file, allowed) in baseline {
        let count = found.get(file).map_or(0, Vec::len);
        if count < *allowed {
            failures.push(format!(
                "{BASELINE}: {} allows {allowed} but has {count}; run `cargo run -q -p xtask -- lint-test-env --shrink`",
                file.0
            ));
        }
    }
    let total: usize = found.values().map(Vec::len).sum();
    if failures.is_empty() {
        println!(
            "lint-test-env: {total} grandfathered environment use(s) in {} Rust test file(s); none new",
            found.len()
        );
        return Ok(());
    }
    for failure in &failures {
        eprintln!("{failure}");
    }
    eprintln!(
        "lint-test-env: tests never read, set or pass on environment variables. Build typed \
         configuration or pass a typed double instead (workspace test rubric, \"Banned in tests\")."
    );
    Err("lint-test-env failed".into())
}

/// Lower each Rust entry to its file's count, keeping every `.py` line as it is.
fn shrink(
    found: &BTreeMap<RepoPath, Vec<Offence>>,
    baseline: &BTreeMap<RepoPath, usize>,
    path: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    for (file, offences) in found {
        let allowed = baseline.get(file).copied().unwrap_or(0);
        if offences.len() > allowed {
            return Err(format!(
                "{}: {} uses exceed the {allowed} grandfathered; --shrink never raises an entry",
                file.0,
                offences.len()
            )
            .into());
        }
    }
    write_baseline(found, path)
}

/// Write the Rust entries from `found`, keeping comments and `.py` lines.
fn write_baseline(
    found: &BTreeMap<RepoPath, Vec<Offence>>,
    path: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let text = std::fs::read_to_string(path)?;
    let mut kept: Vec<String> = text
        .lines()
        .filter(|line| {
            !line
                .split('\t')
                .next()
                .is_some_and(|file| file.ends_with(".rs"))
        })
        .map(str::to_owned)
        .collect();
    kept.extend(
        found
            .iter()
            .map(|(file, offences)| format!("{}\t{}", file.0, offences.len())),
    );
    let (comments, mut entries): (Vec<String>, Vec<String>) = kept
        .into_iter()
        .partition(|line| line.starts_with('#') || line.is_empty());
    entries.sort();
    let mut out = comments.join("\n");
    out.push('\n');
    for entry in entries {
        out.push_str(&entry);
        out.push('\n');
    }
    std::fs::write(path, out)?;
    println!("lint-test-env: baseline written");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn uses(source: &str) -> Vec<String> {
        let mut out = Vec::new();
        find_uses(source.parse().expect("test: source tokenizes"), &mut out);
        out.into_iter().map(|offence| offence.what).collect()
    }

    /// Guards: Every spelling of an environment read, write, import or child-environment call is found, including inside macros, and compile-time `env!` is not.
    /// Kind: policy
    /// Not a type: The rule is about source text other people write; no type in this crate can stop them writing it.
    /// State: none; token streams are built from string literals in memory.
    /// Concurrency: none.
    #[test]
    fn finds_every_spelling_and_spares_compile_time_constants() {
        assert_eq!(uses("std::env::var(\"X\")"), ["env::var"]);
        assert_eq!(
            uses("assert!(env::set_var(\"X\", \"1\"))"),
            ["env::set_var"]
        );
        assert_eq!(
            uses("use std::env::{args, remove_var};"),
            ["imports env::remove_var"]
        );
        assert_eq!(uses("use std::env as e;").len(), 1);
        assert_eq!(
            uses("Command::new(\"x\").env(\"A\", \"b\").envs(m)").len(),
            2
        );
        assert!(uses("env!(\"CARGO_MANIFEST_DIR\"); option_env!(\"X\"); env::args()").is_empty());
        assert!(uses("// std::env::var(\"X\")\nlet s = \"env::var\";").is_empty());
    }

    /// Guards: `cfg(test)` and `cfg(all(test, ..))` mark test code; `cfg(not(test))` does not.
    /// Kind: policy
    /// Not a type: Which attribute spellings mean test-only is a property of Rust's cfg grammar, read from source.
    /// State: none; attributes are parsed from string literals.
    /// Concurrency: none.
    #[test]
    fn cfg_test_counts_but_cfg_not_test_does_not() {
        let file: syn::File = syn::parse_str(
            "#[cfg(test)] fn a() {} #[cfg(all(test, unix))] fn b() {} #[cfg(not(test))] fn c() {} #[tokio::test] async fn d() {}",
        )
        .expect("test: parses");
        let flags: Vec<bool> = file
            .items
            .iter()
            .map(|item| is_test_only(item_attrs(item)))
            .collect();
        assert_eq!(flags, [true, true, false, true]);
    }
}
