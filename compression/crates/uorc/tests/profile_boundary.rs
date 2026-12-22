//! The machine-profile boundary of the UORC container, read from shared vectors.
//!
//! `tests/profiles/containers.tsv` holds whole archives in hex with the verdict
//! each reader gives them. This client reads and writes profile 1 only (the
//! header byte `Uorc.Wire.Frame::machineProfile`, sealed by
//! UORC-SHA256-CHAIN-v1). Profile 2 is a Prism container (PrismPM holo v6,
//! sealed by BLAKE3) that `Uorc.Wire.FrameParse` refuses as
//! `unsupportedProfile`; the same file is read by the Prism-side check in
//! `tools/codec-comparison/container_profiles.py` at the repository root.
//!
//! What is pinned here is what the client already does: a profile 1 archive
//! decodes to its objects, anything else is refused with [`Error::Decode`]
//! (exit status 4) and no output, and `inspect` reports the profile byte it
//! found without accepting the archive.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use uorc::archive::{chain, raw_objects, SEAL};
use uorc::{decompress, decompress_objects, inspect, verify, Error, DEFAULT_DECODE_WORK};

const REFUSAL: &str = "uorc: input is not a decodable stream of self-contained UORC archives";

/// One line of the vector file.
struct Vector {
    id: String,
    class: String,
    profile: u8,
    seal: String,
    accepted: bool,
    prism_accepted: bool,
    objects: Option<Vec<Vec<u8>>>,
    archive: Vec<u8>,
}

fn unhex(text: &str, id: &str) -> Vec<u8> {
    assert!(text.len().is_multiple_of(2), "{id}: odd hex length");
    (0..text.len())
        .step_by(2)
        .map(|at| u8::from_str_radix(&text[at..at + 2], 16).unwrap_or_else(|_| panic!("{id}: hex")))
        .collect()
}

fn verdict(text: &str, id: &str) -> bool {
    match text {
        "accept" => true,
        "reject" => false,
        other => panic!("{id}: verdict {other}"),
    }
}

fn vectors() -> Vec<Vector> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/profiles/containers.tsv");
    let text = fs::read_to_string(&path).expect("vector file");
    let mut out = Vec::new();
    for line in text.lines().filter(|line| !line.starts_with('#')) {
        let fields: Vec<&str> = line.split('\t').collect();
        let [id, class, profile, seal, uorc, prism, objects, archive] = fields[..] else {
            panic!("malformed vector line: {line}");
        };
        let objects = (objects != "!").then(|| {
            objects
                .split(',')
                .map(|object| {
                    if object == "_" {
                        Vec::new()
                    } else {
                        unhex(object, id)
                    }
                })
                .collect()
        });
        out.push(Vector {
            id: id.to_owned(),
            class: class.to_owned(),
            profile: profile.parse().unwrap_or_else(|_| panic!("{id}: profile")),
            seal: seal.to_owned(),
            accepted: verdict(uorc, id),
            prism_accepted: verdict(prism, id),
            objects,
            archive: unhex(archive, id),
        });
    }
    out
}

fn count(vectors: &[Vector], class: &str, profile: u8) -> usize {
    vectors
        .iter()
        .filter(|v| v.class == class && v.profile == profile)
        .count()
}

/// The file is the evidence: an emptied or filtered one must not pass.
#[test]
fn the_vector_file_holds_every_class_for_both_profiles() {
    let vectors = vectors();
    for profile in [1, 2] {
        assert!(
            count(&vectors, "positive", profile) >= 12,
            "positives of profile {profile}"
        );
        assert!(
            count(&vectors, "negative", profile) >= 8,
            "negatives of profile {profile}"
        );
        assert!(
            count(&vectors, "mutation", profile) >= 10,
            "mutations of profile {profile}"
        );
    }
    assert!(vectors
        .iter()
        .any(|v| v.class == "negative" && v.profile == 0));
    assert!(vectors
        .iter()
        .any(|v| v.class == "negative" && v.profile > 2));
    let mut ids: Vec<&str> = vectors.iter().map(|v| v.id.as_str()).collect();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), vectors.len(), "vector ids are unique");
    for v in &vectors {
        assert!(
            matches!(v.class.as_str(), "positive" | "negative" | "mutation"),
            "{}: class",
            v.id
        );
        // The client accepts exactly the well-formed profile 1 archives, and a
        // reader of both profiles accepts exactly the positives.
        assert_eq!(
            v.accepted,
            v.class == "positive" && v.profile == 1,
            "{}",
            v.id
        );
        assert_eq!(v.prism_accepted, v.class == "positive", "{}", v.id);
        assert_eq!(v.objects.is_some(), v.class == "positive", "{}", v.id);
    }
}

/// The `seal` column says which seal the last 32 bytes are; this client can
/// only state UORC-SHA256-CHAIN-v1, and it is the seal of profile 1 alone.
#[test]
fn the_chain_seal_is_named_where_it_holds_and_nowhere_else() {
    for v in vectors() {
        let holds = v.archive.len() >= SEAL && {
            let (preimage, seal) = v.archive.split_at(v.archive.len() - SEAL);
            chain(preimage) == seal
        };
        assert_eq!(holds, v.seal == "sha256-chain", "{}", v.id);
        if v.class == "positive" {
            let named = if v.profile == 1 {
                "sha256-chain"
            } else {
                "blake3"
            };
            assert_eq!(v.seal, named, "{}", v.id);
        }
        if v.class == "mutation" {
            assert_eq!(v.seal, "none", "{}", v.id);
        }
    }
}

#[test]
fn profile_one_archives_decode_to_their_objects_and_are_what_the_client_writes() {
    let mut seen = 0;
    for v in vectors().iter().filter(|v| v.accepted) {
        let objects = v.objects.as_ref().expect("objects of a positive");
        let body = objects.concat();
        let lengths: Vec<u64> = objects.iter().map(|o| o.len() as u64).collect();

        assert_eq!(raw_objects(&body, &lengths), v.archive, "{}", v.id);
        let info = inspect(&v.archive).expect("header");
        assert_eq!((info.format, info.profile), (2, 1), "{}", v.id);
        assert!(info.integrity_ok, "{}", v.id);
        assert_eq!(info.object_lengths, lengths, "{}", v.id);
        assert!(
            verify(&v.archive, Some(&body), DEFAULT_DECODE_WORK).is_ok(),
            "{}",
            v.id
        );
        assert_eq!(
            decompress(&v.archive, DEFAULT_DECODE_WORK),
            Ok(body),
            "{}",
            v.id
        );
        assert_eq!(
            decompress_objects(&v.archive, DEFAULT_DECODE_WORK).as_ref(),
            Ok(objects),
            "{}",
            v.id
        );
        seen += 1;
    }
    assert!(seen >= 12, "profile 1 positives were read");
}

#[test]
fn every_other_container_is_refused_as_undecodable_with_no_output() {
    let mut seen = 0;
    for v in vectors().iter().filter(|v| !v.accepted) {
        assert_eq!(
            verify(&v.archive, None, DEFAULT_DECODE_WORK).map(|_| ()),
            Err(Error::Decode),
            "{}",
            v.id
        );
        assert_eq!(
            decompress(&v.archive, DEFAULT_DECODE_WORK),
            Err(Error::Decode),
            "{}",
            v.id
        );
        assert_eq!(
            decompress_objects(&v.archive, DEFAULT_DECODE_WORK),
            Err(Error::Decode),
            "{}",
            v.id
        );
        seen += 1;
    }
    assert!(seen >= 60, "refused vectors were read");
}

/// A Prism profile 2 container is well formed for its own readers. Here its
/// header is reported as found (profile 2) and its BLAKE3 seal is not taken
/// for the chain seal, so it is never reported intact.
#[test]
fn a_sealed_profile_two_container_is_reported_as_profile_two_and_never_intact() {
    let mut seen = 0;
    for v in vectors()
        .iter()
        .filter(|v| v.class == "positive" && v.profile == 2)
    {
        let info = inspect(&v.archive).expect("header");
        assert_eq!((info.format, info.profile), (2, 2), "{}", v.id);
        assert!(!info.integrity_ok, "{}", v.id);
        seen += 1;
    }
    assert!(seen >= 12, "profile 2 positives were read");
}

/// Relabelling changes a sealed byte: neither profile's archive passes as the other's.
#[test]
fn a_relabelled_archive_is_refused_under_either_profile() {
    let relabelled: Vec<Vector> = vectors()
        .into_iter()
        .filter(|v| v.id.contains("-relabelled-"))
        .collect();
    assert!(relabelled.iter().any(|v| v.profile == 1));
    assert!(relabelled.iter().any(|v| v.profile == 2));
    for v in relabelled {
        assert!(!v.accepted && !v.prism_accepted, "{}", v.id);
        assert!(
            !inspect(&v.archive).expect("header").integrity_ok,
            "{}",
            v.id
        );
    }
}

fn uorc(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_uorc"))
        .args(args)
        .output()
        .expect("run uorc")
}

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

/// The command line gives one diagnostic and one exit status for every refused
/// container, and leaves nothing behind.
#[test]
fn the_command_line_refuses_with_status_four_and_one_diagnostic() {
    let dir = scratch("profile-boundary");
    let mut refused = 0;
    let mut accepted = 0;
    for v in vectors() {
        let file = dir.join(format!("{}.uorc", v.id));
        fs::write(&file, &v.archive).expect("write vector");
        let path = file.to_str().expect("utf-8 path");
        let checked = uorc(&["verify", path]);
        if v.accepted {
            assert_eq!(checked.status.code(), Some(0), "{}: {checked:?}", v.id);
            accepted += 1;
        } else {
            assert_eq!(checked.status.code(), Some(4), "{}: {checked:?}", v.id);
            assert!(checked.stdout.is_empty(), "{}: {checked:?}", v.id);
            assert_eq!(
                String::from_utf8_lossy(&checked.stderr).trim_end(),
                REFUSAL,
                "{}",
                v.id
            );
            let output = dir.join(format!("{}.out", v.id));
            let restored = uorc(&[
                "decompress",
                path,
                "-o",
                output.to_str().expect("utf-8 path"),
            ]);
            assert_eq!(restored.status.code(), Some(4), "{}: {restored:?}", v.id);
            assert!(!output.exists(), "{}: a refused archive left output", v.id);
            refused += 1;
        }
        fs::remove_file(&file).expect("remove vector");
    }
    assert!(
        accepted >= 12 && refused >= 60,
        "{accepted} accepted, {refused} refused"
    );
    assert_eq!(fs::read_dir(&dir).expect("read dir").count(), 0);
}
