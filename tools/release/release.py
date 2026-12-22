"""Test the staged crate registry and optionally the published release."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET

from tools.testing.native_tests import NM_LIB_FFI_TARGETS, ROOT, enter_checkout

# Distribution approvals and independent test targets. See DES-REL-003.
CRATES = {
    "g0-ir": (ROOT / "crates/g0-ir", "//crates/g0-ir:g0_ir_lib_test"),
    "vex-format": (None, "//crates/g0-ir:vex_format_contract_test"),
}


VEX_VERSION = "0.1.0"
VEX_CHECKSUM = "22aace42bfccd4cca950c94d0fb3b485528dcb4c3fcfbd8856bd47ecd14f2a45"
VEX_REVISION = "62744c6af312f4ef6f2831ea487330738727001d"
REGISTRY_SOURCE = "registry+https://github.com/rust-lang/crates.io-index"


def toolchains():
    for tool, version in (("bazel", "9.3.3"), ("rustc", "1.99.1")):
        actual = subprocess.check_output([tool, "--version"], cwd=ROOT, text=True)
        if actual.split()[:2] != [tool, version]:
            raise ValueError(f"expected {tool} {version}, got {actual}")


def inventory(native):
    # The collector rejects mismatched identities before this count check.
    if native["cargo_cases"] + 1 != sum(native["counts"].values()):
        raise ValueError("expected Cargo discovery plus the Bazel generated test")
    ffi_targets = set(NM_LIB_FFI_TARGETS)
    expected_ffi = ffi_targets if native["nm_lib_ffi"] else set()
    if ffi_targets.intersection(native["targets"]) != expected_ffi:
        raise ValueError("nm_lib FFI discovery disagrees with archive selection")
    for _, label in CRATES.values():
        cases = native["targets"].get(label, {}).get("cases", {})
        if not cases or any(case["status"] != "passed" for case in cases.values()):
            raise ValueError(f"missing passing crate tests: {label}")


STATIC_BASELINE = ROOT / "crates/g0-ir/tests/fixtures/static-profile-baseline.json"
STATIC_BACKENDS = ("rust", "coreai", "nm_lib", "pytorch", "tensorflow")
P0_WORKLOADS = {
    "conv_relu_pool_dense", "delay_three", "delay_three_1", "delay_three_16",
    "delay_three_256", "delay_three_4096", "tinymodel", "deep_mlp", "text_encoder",
    "mv_63_17", "mv_512_1024", "mv_1024_1024", "mv_1024_512",
}


def static_profile_snapshot(bin_dir, corpus):
    """Compare the same static cases through the real CLI entry points."""
    env = dict(os.environ, PATH=str(bin_dir) + os.pathsep + os.environ["PATH"])
    cli = bin_dir / "g0-ir"
    cases = json.loads((corpus / "manifest.json").read_text())["cases"]
    profiles = {}
    for backend in STATIC_BACKENDS:
        profile = json.loads(subprocess.check_output([cli, "capabilities", backend], env=env))
        # Runtime envelopes are an additive extension to the static contract.
        profile["g0_ir"].pop("runtime_versions", None)
        verdicts = {}
        for case in cases:
            modes = {}
            for mode, flags in (("optimized", []), ("unoptimized", ["--no-optimize"])):
                weights = [] if backend == "nm_lib" else ["--weights", corpus]
                result = subprocess.run(
                    [cli, backend, corpus / case["graph"], *weights, *flags],
                    env=env, capture_output=True, check=False)
                if result.returncode not in (0, 1):
                    raise ValueError(f"{backend}/{case['name']}: unexpected CLI status {result.returncode}")
                record = {"accepted": result.returncode == 0}
                if record["accepted"] and backend == "rust":
                    record["source_sha256"] = hashlib.sha256(result.stdout).hexdigest()
                modes[mode] = record
            verdicts[case["name"]] = modes
        if not any(row["optimized"]["accepted"] for row in verdicts.values()):
            raise ValueError(f"{backend}: no accepted static cases")
        profiles[backend] = {"profile": profile, "cases": verdicts}
    return profiles


def static_profile_contract():
    baseline = json.loads(STATIC_BASELINE.read_text())
    subprocess.run(["cargo", "build", "--locked", "--workspace", "--bins"], cwd=ROOT, check=True)
    metadata = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--locked", "--offline", "--format-version=1"], cwd=ROOT))
    actual = static_profile_snapshot(Path(metadata["target_directory"]) / "debug",
                                     ROOT / "crates/g0-ir/tests/fixtures/conformance")
    for backend in STATIC_BACKENDS:
        if actual[backend] != baseline["backends"][backend]:
            raise ValueError(f"{backend}: static profile, case verdict or Rust source differs from P0")


def static_examples_contract():
    baseline = json.loads(STATIC_BASELINE.read_text())
    for name, digest in baseline["examples"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"existing example changed from P0: {name}")
    subprocess.run(["cargo", "check", "--locked", "-p", "g0-ir", "--examples"], cwd=ROOT, check=True)


def static_allocation_evidence():
    """Revalidate the paired, warm-allocation measurements committed with P0/P3."""
    for host in ("macos-arm64", "linux-x86-64"):
        p0 = json.loads((ROOT / "benchmarks/results/dynamic-p0" /
                         f"{host}-paired-runtime.json").read_text())
        scan = json.loads((ROOT / "benchmarks/results/scan-p3" /
                           f"{host}-prepared-paired.json").read_text())
        for data, rounds in ((p0, 5), (scan, 6)):
            if (set(data["cases"]) != P0_WORKLOADS or data["repeats"] != rounds
                    or data["warmup"] != 50 or data["samples"] != 500):
                raise ValueError(f"{host}: incomplete paired allocation evidence")
            for name, case in data["cases"].items():
                runs = case["runs"] if "runs" in case else case
                if len(runs) != rounds:
                    raise ValueError(f"{host}/{name}: incomplete paired rounds")
                for run in runs:
                    pairs = (("reference", "previous_reference"), ("rust", "previous_rust")) if data is p0 else (
                        ("candidate", "baseline"), ("candidate", "previous"))
                    for current, previous in pairs:
                        for field in ("allocations", "allocated_bytes", "batch_size"):
                            if run[current][field] != run[previous][field]:
                                raise ValueError(f"{host}/{name}: unequal paired {field}")
                        if len(run[current]["samples_ns"]) != 500 or len(run[previous]["samples_ns"]) != 500:
                            raise ValueError(f"{host}/{name}: incomplete samples")
                        if data is scan and run[current]["source_sha256"] != run[previous]["source_sha256"]:
                            raise ValueError(f"{host}/{name}: generated source differs")


def check_dependencies(packages):
    manifests = {p["name"]: p for p in packages}
    g0_ir = manifests.get("g0-ir")
    if not g0_ir or Path(g0_ir["manifest_path"]) != CRATES["g0-ir"][0] / "Cargo.toml":
        raise ValueError("missing or misplaced release crate: g0-ir")
    vex = manifests.get("vex-format")
    if not vex or vex.get("version") != VEX_VERSION or vex.get("source") != REGISTRY_SOURCE:
        raise ValueError("unapproved published dependency: vex-format")
    normal = [dep for dep in g0_ir["dependencies"] if dep["kind"] is None]
    if len(normal) != 1:
        raise ValueError("unapproved normal dependency count for g0-ir")
    dependency, = normal
    if (dependency["name"] != "vex-format" or dependency.get("path") is not None
            or dependency.get("source") != REGISTRY_SOURCE
            or dependency.get("req") != f"={VEX_VERSION}"
            or dependency.get("optional") or dependency.get("target") is not None):
        raise ValueError("unapproved normal dependency: g0-ir -> vex-format")
    if any(dep["kind"] is None for dep in vex["dependencies"]):
        raise ValueError("unapproved normal dependency of vex-format")


def published_vex_archive(package):
    source = Path(package["manifest_path"])
    archive = source.parents[3] / "cache" / source.parents[1].name / f"vex-format-{VEX_VERSION}.crate"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != VEX_CHECKSUM:
        raise ValueError("published vex-format archive checksum mismatch")
    return archive


def stage_registry(directory, versions, vex_archive):
    registry = directory / "package/tmp-registry"
    registry.mkdir(parents=True, exist_ok=True)
    g0_ir_name = f"g0-ir-{versions['g0-ir']}.crate"
    g0_ir_archive = directory / "package" / g0_ir_name
    if not g0_ir_archive.exists():
        g0_ir_archive = directory / "package/tmp-crate" / g0_ir_name
    shutil.copyfile(g0_ir_archive, registry / g0_ir_name)
    shutil.copyfile(vex_archive, registry / vex_archive.name)
    dependency = dict(name="vex-format", req=f"={VEX_VERSION}", features=[], optional=False,
                      default_features=True, target=None, kind="normal", registry=None)
    for name, deps in (("g0-ir", [dependency]), ("vex-format", [])):
        version = versions[name]
        archive = registry / f"{name}-{version}.crate"
        index = registry / "index" / name[:2] / name[2:4] / name
        index.parent.mkdir(parents=True, exist_ok=True)
        index.write_text(json.dumps(dict(name=name, vers=version, deps=deps,
                                        cksum=hashlib.sha256(archive.read_bytes()).hexdigest(),
                                        features={}, yanked=False, rust_version="1.85")) + "\n")
    return registry


def candidate_files(directory):
    return {path.relative_to(directory).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in directory.rglob("*") if path.is_file()}


def check_document_links(root, documents):
    """Check relative Markdown links and heading/source-line anchors."""
    import re
    from urllib.parse import unquote, urlsplit

    root = root.resolve()
    for document in documents:
        document = document.resolve()
        for link in re.findall(r"\]\(([^)]+)\)", document.read_text()):
            url = urlsplit(link)
            if url.scheme or url.netloc:
                continue
            target = (document.parent / unquote(url.path)).resolve() if url.path else document.resolve()
            if not target.is_relative_to(root) or not target.exists():
                raise ValueError(f"{document.relative_to(root)}: broken link {link}")
            anchor = unquote(url.fragment)
            if not anchor:
                continue
            if target.suffix == ".md":
                headings = re.findall(r"^#+ (.+)$", target.read_text(), re.M)
                slugs = {re.sub(r"[^\w -]", "", heading.lower()).replace(" ", "-") for heading in headings}
                if anchor not in slugs:
                    raise ValueError(f"{document.relative_to(root)}: missing heading {link}")
            elif re.fullmatch(r"L[0-9]+", anchor):
                if not 1 <= int(anchor[1:]) <= len(target.read_text().splitlines()):
                    raise ValueError(f"{document.relative_to(root)}: missing source line {link}")


# The published vex-format 0.1.0 MIT notice retains its original attribution.
VEX_MIT_SHA256 = "ded8acf6a845acb08d1a01b50e0aee935ca9fbe6b125d9a4c75feabbe4a94fc0"


def matches_license(path, *, vex):
    text = path.read_bytes()
    if vex:
        return hashlib.sha256(text).hexdigest() == VEX_MIT_SHA256
    return text == (ROOT / "LICENSE").read_bytes()


def check_package_metadata(package, directory):
    name, version = package["name"], package["version"]
    expected_license = "MIT" if name == "g0-ir" else "MIT OR Apache-2.0"
    if (package["authors"] != ["tragisch"] or package["license"] != expected_license
            or package["documentation"] != f"https://docs.rs/{name}/{version}"
            or package["repository"] != ("https://github.com/tragisch/g0-ir" if name == "g0-ir"
                                         else "https://github.com/tragisch/vex-format")
            or not package["keywords"] or not package["categories"] or not package["description"]):
        raise ValueError(f"{name}: inconsistent publication metadata")
    # The published dependency provides MIT as one of its two license options.
    license_name = "LICENSE" if name == "g0-ir" else "LICENSE-MIT"
    if not matches_license(directory / license_name, vex=name == "vex-format"):
        raise ValueError(f"{name}: inconsistent MIT license text")
    if name == "g0-ir":
        citation = (directory / "CITATION.cff").read_text().splitlines()
        if (f"version: {version}" not in citation or "  - name: tragisch" not in citation
                or "license: MIT" not in citation):
            raise ValueError("G0-IR: inconsistent citation metadata")


def check_archive_files(name, source, unpacked):
    paths = ["src", "tests"]
    expected = {"Cargo.toml", "Cargo.toml.orig", "Cargo.lock", ".cargo_vcs_info.json",
                "src/lib.rs"}
    if name == "g0-ir":
        paths.append("spec")
        expected.update({"LICENSE", "src/bin/g0-ir.rs", "examples/external_backend.rs", "examples/mnist_pipeline.rs",
                         "examples/simple_mlp.rs", "examples/simple_mlp_dot.rs", "README.md",
                         "CHANGELOG.md", "CITATION.cff"})
        tracked = subprocess.check_output(["git", "ls-files", "-z", "--", *paths],
                                          cwd=source, text=True).split("\0")
        expected.update(path for path in tracked if path)
    else:
        expected.update({"LICENSE-APACHE", "LICENSE-MIT", "README.md", "CHANGELOG.md",
                         "src/network.plist", "tests/network-v2.layout"})
    actual = {p.relative_to(unpacked).as_posix() for p in unpacked.rglob("*") if p.is_file()}
    if actual != expected:
        raise ValueError(f"{name}: missing {sorted(expected - actual)}, unexpected {sorted(actual - expected)}")


def verify_archive(unpacked, version, env):
    for args in (["check", "--all-targets"], ["test"], ["doc", "--no-deps"]):
        subprocess.run(["cargo", f"+{version}", *args, "--locked", "--offline"],
                       cwd=unpacked, env=env, check=True)


def check_bazel_metadata(packages):
    g0_ir = next(p for p in packages if p["name"] == "g0-ir")
    vex = next(p for p in packages if p["name"] == "vex-format")
    if any(p["license"] != "MIT" for p in packages if p["source"] is None):
        raise ValueError("G0-IR workspace package license must be MIT")
    if vex["license"] != "MIT OR Apache-2.0":
        raise ValueError("vex-format no longer declares the approved MIT option")

    expected = {
        f"pkg:bazel/g0-ir@{g0_ir['version']}",
        f"pkg:cargo/vex-format@{vex['version']}",
    }
    targets = ["//:package_metadata", "//:license", "@vex_format//:package_metadata", "@vex_format//:license"]
    # Read the outputs of this build, since cquery can also return metadata
    # targets in the null configuration of their consumers.
    with tempfile.TemporaryDirectory() as tmp:
        events = Path(tmp) / "build.json"
        subprocess.run(["bazel", "build", "--lockfile_mode=error", f"--build_event_json_file={events}",
                        *targets], cwd=ROOT, check=True)
        files = [Path(*file["pathPrefix"], file["name"])
                 for line in events.read_text().splitlines()
                 for file in json.loads(line).get("namedSetOfFiles", {}).get("files", [])
                 if file["name"].endswith(".package-metadata.json")]
    execroot = Path(subprocess.check_output(["bazel", "info", "execution_root", "--lockfile_mode=error"],
                                           cwd=ROOT, text=True).strip())
    actual = set()
    for path in files:
        metadata = json.loads((execroot / path).read_text())
        actual.add(metadata["purl"])
        license_path = metadata["attributes"]["build.bazel.attribute.license"]
        license_info = json.loads((execroot / license_path).read_text())
        if (license_info["expression"] != {"kind": license_info["kind"]}
                or license_info["kind"]["identifier"] != "MIT"
                or not matches_license(execroot / license_info["text"], vex=metadata["purl"].startswith("pkg:cargo/vex-format@"))):
            raise ValueError(f"{metadata['purl']}: inconsistent Bazel license metadata")
    if actual != expected or len(files) != len(expected):
        raise ValueError("Bazel package identity disagrees with Cargo")

    # Verify the metadata reaches the libraries, including all local plugins.
    query = 'kind("rust_library", //...) + @vex_format//:vex_format'
    rules = ET.fromstring(subprocess.check_output(
        ["bazel", "query", query, "--output=xml", "--lockfile_mode=error"], cwd=ROOT))
    for rule in rules.findall("rule"):
        label = rule.attrib["name"]
        metadata = "@vex_format//:package_metadata" if label.startswith("@vex_format//") else "//:package_metadata"
        if metadata not in {item.attrib["name"] for item in rule.findall("rule-input")}:
            raise ValueError(f"{label}: missing Bazel package metadata")


def packaged_consumer(output=None):
    for filename, source in (("CHANGELOG.md", "docs/CHANGELOG.md"), ("CITATION.cff", "CITATION.cff")):
        if (CRATES["g0-ir"][0] / filename).read_bytes() != (ROOT / source).read_bytes():
            raise ValueError(f"{filename}: repository and crate metadata differ")
    workspace = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--offline", "--locked", "--format-version=1"], cwd=ROOT))
    check_dependencies(workspace["packages"])
    check_bazel_metadata(workspace["packages"])
    versions = {p["name"]: p["version"] for p in workspace["packages"] if p["name"] in CRATES}
    vex_archive = published_vex_archive(next(p for p in workspace["packages"] if p["name"] == "vex-format"))
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        subprocess.run(["cargo", "package", "--locked", "--offline", "--allow-dirty",
                        "--no-verify", "--target-dir", tmp, "--package=g0-ir"],
                       cwd=ROOT, check=True)
        # Stage G0-IR and the checksum-verified published VeX dependency together.
        registry = stage_registry(directory, versions, vex_archive)
        home = directory / "staged"
        home.mkdir()
        (home / "config.toml").write_text(f"""[source.crates-io]
replace-with = "staged"
[source.staged]
local-registry = {json.dumps(str(registry))}
""")
        (directory / "src").mkdir()
        shutil.copyfile(Path(__file__).with_name("consumer.rs"), directory / "src/main.rs")
        (directory / "src/bin").mkdir()
        shutil.copyfile(Path(__file__).with_name("independent.rs"), directory / "src/bin/independent.rs")
        (directory / "Cargo.toml").write_text(f"""[package]
name = "consumer"
version = "0.0.0"
edition = "2021"
[dependencies]
g0-ir = "={versions['g0-ir']}"
""")
        env = dict(os.environ, CARGO_HOME=str(home), CARGO_TARGET_DIR=str(directory / "target"))
        command = ["cargo", "+1.99.1", "metadata", "--format-version=1"]
        metadata = json.loads(subprocess.check_output([*command, "--offline"], cwd=directory, env=env))
        packages = {p["name"]: p for p in metadata["packages"]}
        if len(metadata["packages"]) != len(CRATES) + 1 or any(
                name not in packages or packages[name]["version"] != version
                or not (packages[name]["source"] or "").startswith("registry+")
                for name, version in versions.items()):
            raise ValueError("unexpected consumer dependency")
        for name in CRATES:
            unpacked = Path(packages[name]["manifest_path"]).parent
            if not packages[name]["readme"] or not (unpacked / packages[name]["readme"]).is_file():
                raise ValueError(f"{name}: missing package readme")
            check_document_links(unpacked, sorted(unpacked.rglob("*.md")))
            check_package_metadata(packages[name], unpacked)
        if any(packages[name]["rust_version"] != "1.85" for name in CRATES):
            raise ValueError("update the minimum compiler check")
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        for name, (source, _) in CRATES.items():
            archive = registry / f"{name}-{versions[name]}.crate"
            subprocess.run(["tar", "-xf", archive], cwd=directory, check=True)
            unpacked = directory / archive.stem
            check_archive_files(name, source, unpacked)
            vcs = json.loads((unpacked / ".cargo_vcs_info.json").read_text())
            if name == "vex-format":
                if vcs["git"] != {"sha1": VEX_REVISION} or vcs["path_in_vcs"] != "":
                    raise ValueError("vex-format: wrong published source revision")
            else:
                if vcs["git"]["sha1"] != revision or ROOT / vcs["path_in_vcs"] != source:
                    raise ValueError(f"{name}: wrong source revision or directory")
                for path in ("Cargo.toml.orig", "src/lib.rs"):
                    if (unpacked / path).read_bytes() != (source / path.removesuffix(".orig")).read_bytes():
                        raise ValueError(f"{name}: wrong package contents for {path}")
        for version in ("1.85.0", "1.99.1"):
            for name in CRATES:
                verify_archive(directory / f"{name}-{versions[name]}", version, env)
            for binary in ("consumer", "independent"):
                subprocess.run(["cargo", f"+{version}", "run", "--bin", binary, "--offline", "--locked"],
                               cwd=directory, env=env, check=True)
        if output:
            shutil.copytree(registry, output / "registry", ignore=shutil.ignore_patterns(".cargo-lock"))
            shutil.copytree(directory / "src", output / "src")
            shutil.copyfile(Path(__file__).with_name("reproduce.sh"), output / "reproduce.sh")
            for path in ("Cargo.toml", "Cargo.lock"):
                shutil.copyfile(directory / path, output / path)
            return candidate_files(output)


def published_consumer(candidate):
    subprocess.run(["sh", candidate / "reproduce.sh", "--published"], check=True)


if __name__ == "__main__":
    enter_checkout()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-report", type=Path)
    args = parser.parse_args()
    if args.native_report:
        inventory(json.loads(args.native_report.read_text()))
    toolchains()
    packaged_consumer()
