"""Assign each output voxel to one class, with explicit anatomical priority."""

import hashlib
from time import perf_counter

import numpy as np
from .config import BODY_NAME, FAT_LABEL_NAME, MANUAL_LABELS, REMOVED_NAME
from .air_fat import remove_small_air_islands, remove_small_components

# Per ownership pass only. Larger protected sets fall back to live reads.
_PROTECTED_MASK_BUDGET = 64 * 1024**2

# Small direct predictions can fall below the general component threshold.
# Anatomy priority and body clipping still apply to all of these labels.
ISLAND_CLEANUP_EXEMPT_NAMES = {
    "Pituitary", "Glottis", "Larynx_SG", "BuccalMucosa", "Cavity_Oral", "Lips",
    "Brainstem", "costal_cartilages", "Thyroid", "ThyroidCartilage", "Hyoid",
    "Submandibular_L", "Submandibular_R", "Parotid_L", "Parotid_R",
    "InternalCarotid_L", "InternalCarotid_R", "InternalJugular_L", "InternalJugular_R",
    "CarotidArtery_L", "CarotidArtery_R",
    "CommonCarotidArtery_L", "CommonCarotidArtery_R",
    "SubclavianArtery_L", "SubclavianArtery_R",
    "brachiocephalic_vein_left", "brachiocephalic_vein_right", "brachiocephalic_trunk",
    "aorta", "pulmonary_vein", "superior_vena_cava", "inferior_vena_cava", "Oesophagus",
    "EyeLens_L", "EyeLens_R", "OpticNerve_L", "OpticNerve_R",
}


def reconcile_support(mask, interior, skin, write, read):
    """Keep the bed reference outside the final envelope, including its skin."""
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != interior.shape or mask.shape != skin.shape:
        raise RuntimeError("Support does not match the reference CT grid.")
    conflict = mask & (interior | skin)
    count = int(np.count_nonzero(conflict))
    if not count:
        return mask, 0
    cleaned = mask & ~conflict
    write(cleaned)
    if not np.array_equal(np.asarray(read(), dtype=bool), cleaned):
        raise RuntimeError("Support cleanup failed verification on the CT grid. "
                           "Check the Support and Body geometry before continuing.")
    return cleaned, count


class PendingMasks:
    """Stage new labelmaps until ownership is resolved. Never cache MRML reads."""

    def __init__(self, shape, live_read, live_write, budget=512 * 1024**2):
        self.shape = shape
        self.live_read = live_read
        self.live_write = live_write
        self.remaining = budget
        self.pending = {}

    def read(self, name):
        if name not in self.pending:
            return self.live_read(name)
        start, stop, bits = self.pending[name]
        mask = np.zeros(self.shape, dtype=bool)
        slab = mask[start:stop]
        slab[:] = np.unpackbits(bits, count=slab.size).reshape(slab.shape)
        return mask

    def stage(self, name, mask):
        if mask.shape != self.shape:
            raise ValueError("Mask does not match CT dimensions: " + name)
        if name in self.pending:
            self.remaining += self.pending.pop(name)[2].nbytes
        planes = np.flatnonzero(mask.any(axis=(1, 2)))
        start, stop = (planes[0], planes[-1]+1) if planes.size else (0, 0)
        slab = mask[start:stop]
        if (slab.size + 7) // 8 > self.remaining:
            self.live_write(name, mask)
            return
        bits = np.packbits(slab.astype(bool, copy=False))
        self.remaining -= bits.nbytes
        self.pending[name] = (start, stop, bits)

    def write(self, name, mask):
        # A changed ownership result supersedes the candidate immediately.
        if name in self.pending:
            self.remaining += self.pending.pop(name)[2].nbytes
        self.live_write(name, mask)

    def flush(self, update=None):
        # Unchanged and empty predictions also need a real stored segment.
        count = len(self.pending)
        for name in list(self.pending):
            if update:
                update("Storing final label: %s..." % name)
            self.write(name, self.read(name))
        return count


def partition_voxels(read_mask, write_mask, names, priority, interior, skin,
                     fill_gaps=True, diagnostic_name=REMOVED_NAME, update=None,
                     air_minimum_size_voxels=0, minimum_island_voxels=0, locked_names=(),
                     log_timing=None, commit_pending=None, mouth_air=None, nasal_air=None):
    """Stream one class at a time; higher-priority classes claim voxels first.

    The domain is the saved body interior plus its disjoint skin. Residual
    unlabeled voxels remain background when no catch-all class is configured.
    Re-read written masks to verify the actual stored output before returning.
    """
    started = perf_counter()
    read_seconds = write_seconds = cleanup_seconds = 0.0
    reads = writes = empty_skips = identical_skips = protected_hits = 0
    interior = np.asarray(interior, dtype=bool)
    skin = np.asarray(skin, dtype=bool)
    if interior.shape != skin.shape:
        raise ValueError("Skin and interior reference grids differ.")
    if len(names) != len(set(names)) or len(priority) != len(set(priority)):
        raise RuntimeError("Class names and priority entries must be unique.")
    if minimum_island_voxels < 0:
        raise ValueError("Common minimum island size must be nonnegative.")

    if "GTV" in names and "GTV" not in priority:
        priority = [priority[0], "GTV"] + list(priority[1:])
    unknown = set(names) - set(priority) - set(MANUAL_LABELS) - {diagnostic_name}
    if unknown:
        raise RuntimeError("No voxel priority defined for classes: %s" % ", ".join(sorted(unknown)))
    # Legacy results used BodyShell; treat it as the Body class for ownership
    # checks so existing scenes remain resumable.
    body_name = (BODY_NAME if BODY_NAME in names else
                 ("BodyShell" if "BodyShell" in names else BODY_NAME))
    fat_name = FAT_LABEL_NAME if FAT_LABEL_NAME in names else ("Other" if "Other" in names else None)
    without_body = body_name not in names
    if without_body and (fill_gaps or np.any(skin) or set(names) - {"Bone", "GTV", diagnostic_name}):
        raise RuntimeError("Body is required for this operation.")
    if not priority or (body_name == "BodyShell" and priority[0] not in (BODY_NAME, "Body", "BodyShell")) \
            or (body_name != "BodyShell" and priority[0] not in (BODY_NAME, "Body")):
        raise RuntimeError("Priority must put Body first.")
    # Internal tissue ordering remains configurable within these fixed stages.
    # Keep dedicated craniofacial bone classes ahead of the generic Bone mask;
    # otherwise the generic prediction consumes their voxels and Skull/Mandible
    # appear as disconnected remnants.
    named_bone_classes = {"Skull", "Mandible", "C1", "C2", "C3", "C4", "C5", "C6", "C7"}
    priority = ([body_name] + (["GTV"] if "GTV" in priority else [])
                + [name for name in MANUAL_LABELS if name in names]
                + [name for name in priority if name in named_bone_classes]
                + (["Bone"] if "Bone" in priority else [])
                + [name for name in priority if name not in (BODY_NAME, "Body", "BodyShell", "GTV", "Bone", "Trachea", "Air", FAT_LABEL_NAME, "Other")
                   and name not in named_bone_classes and name not in MANUAL_LABELS]
                + (["Trachea"] if "Trachea" in priority else [])
                + (["Air"] if "Air" in priority else [])
                + ([fat_name] if fat_name is not None else []))
    # The specialist mask must precede both general masks even for a custom order.
    if "Brainstem" in names:
        first = min(priority.index(name) for name in ("Brainstem", "Brain", "SpinalCord") if name in priority)
        priority.remove("Brainstem")
        priority.insert(first, "Brainstem")
    domain = interior | skin
    claimed = skin.copy()
    report = {"classes": {}, "overlap_voxels": 0, "unassigned_voxels": 0, "outside_voxels": 0}

    def load(name):
        nonlocal reads, read_seconds
        start = perf_counter()
        mask = np.asarray(read_mask(name), dtype=bool)
        read_seconds += perf_counter() - start
        reads += 1
        if mask.shape != interior.shape:
            raise RuntimeError("Class %s does not match the reference CT grid." % name)
        return mask

    def store(name, result, original=None):
        nonlocal writes, write_seconds, identical_skips
        if original is not None and np.array_equal(original, result):
            identical_skips += 1
            if name != body_name and name not in airway_fingerprints:
                unchanged[name] = fingerprint(result)
            return
        start = perf_counter()
        write_mask(name, result)
        if commit_pending is not None and name not in airway_fingerprints:
            stored_fingerprints[name] = fingerprint(result)
        write_seconds += perf_counter() - start
        writes += 1

    locked = (set(locked_names) | set(MANUAL_LABELS)) & set(names)
    paired_airway = {"Trachea", "Air"} <= (set(names) - locked)
    stored_fingerprints = {}
    airway_fingerprints = {}
    fingerprints = {}
    unchanged = {}
    protected_bits = {}
    available_bytes = _PROTECTED_MASK_BUDGET
    clipped_locked = set()
    def fingerprint(mask):
        return hashlib.sha256(np.packbits(mask)).hexdigest()
    # Validate all protected edits before writing any output mask.
    for name in priority:
        if name not in locked:
            continue
        mask = load(name)
        if name == body_name:
            if not np.array_equal(mask, skin):
                raise RuntimeError("Protected Body differs from the saved shell. Resolve the shell edit explicitly before continuing.")
        else:
            if not without_body:
                outside = int(np.count_nonzero(mask & ~domain))
                if outside:
                    clipped_locked.add(name)
                # Only outside-domain artifacts may be removed from protected edits.
                mask = mask & domain
                report["classes"][name] = {"outside_candidates_removed": outside}
            if np.any(mask & claimed):
                raise RuntimeError("Protected manual segments overlap at %s. Resolve overlaps in Segment Editor; no protected voxels were changed." % name)
            if not without_body and np.any(mask & ~interior):
                raise RuntimeError("Protected %s extends outside the body interior. Correct its geometry explicitly before continuing." % name)
            claimed |= mask
            if without_body:
                domain |= mask
        count = int(np.count_nonzero(mask))
        packed = np.packbits(mask)
        fingerprints[name] = hashlib.sha256(packed).hexdigest()
        if count and name != body_name and packed.nbytes <= available_bytes:
            protected_bits[name] = packed
            available_bytes -= packed.nbytes
        del packed
        report["classes"].setdefault(name, {}).update({"voxels": count, "protected": True})
    if diagnostic_name in locked:
        fingerprints[diagnostic_name] = fingerprint(load(diagnostic_name))

    # Write only after all protected edits passed preflight validation.
    for name in clipped_locked:
        store(name, load(name) & domain)

    preflight_done = perf_counter()
    for index, name in enumerate(priority):
        if name not in names or name in locked or (paired_airway and name == "Trachea"):
            continue
        if update:
            update("Assigning exclusive voxel ownership: %s..." % name)
        original = mask = load(name)
        # Body can restore a shell, Air can acquire Trachea voxels, and a
        # residual class can receive gaps even with no input voxels.
        if (name not in (body_name, "Air") and not (name == fat_name and fill_gaps)
                and not np.any(mask)):
            empty_skips += 1
            unchanged[name] = None
            report["classes"][name] = {
                "voxels": 0, "overlapping_candidates": 0, "residual_fill_added": 0,
                "outside_candidates_removed": 0, "small_air_islands_removed": 0,
                "small_air_voxels_removed": 0, "common_small_islands_removed": 0,
                "common_small_voxels_removed": 0,
            }
            continue
        trachea_candidate = None
        # Preserve the former combined Air geometry through both island filters.
        # A connected airway can have small parts on either side of the split.
        if paired_airway and name == "Air":
            trachea_candidate = load("Trachea")
            mask = mask | trachea_candidate
        candidate = skin if name == body_name else mask if without_body else mask & interior
        candidate_bits = None
        for protected in priority[index + 1:]:
            if protected not in locked or not report["classes"][protected]["voxels"]:
                continue
            if protected in protected_bits:
                if candidate_bits is None:
                    candidate_bits = np.packbits(candidate)
                conflict = np.any(candidate_bits & protected_bits[protected])
                protected_hits += 1
            else:
                conflict = np.any(candidate & load(protected))
            if conflict:
                raise RuntimeError("Updating %s conflicts with protected %s. Include %s in the update or resolve the overlap manually." % (name, protected, protected))
        del candidate_bits
        overlap = int(np.count_nonzero(mask & claimed))
        if name == body_name:
            # Restore the exact saved shell, even if a previous run damaged it.
            clean = skin.copy()
        elif without_body:
            # Explicit Bone/GTV-only runs have no body boundary to clip against.
            clean = mask & ~claimed
            domain |= clean
        else:
            clean = candidate & ~claimed
        cleanup_start = perf_counter()
        removed_islands = removed_air_voxels = 0
        retained = tuple(ref for ref in (mouth_air, nasal_air) if ref is not None) if name == "Air" else ()
        if name == "Air":
            clean, removed_islands, removed_air_voxels = remove_small_air_islands(
                clean, air_minimum_size_voxels, trachea_candidate, preserve=retained
            )
        common_removed_islands = common_removed_voxels = 0
        # The saved shell must survive exactly, including disconnected edge fragments.
        if name not in (body_name, diagnostic_name) and name not in ISLAND_CLEANUP_EXEMPT_NAMES:
            clean, common_removed_islands, common_removed_voxels = remove_small_components(
                clean, minimum_island_voxels, trachea_candidate,
                preserve=retained
            )
        cleanup_seconds += perf_counter() - cleanup_start
        filled = 0
        if name == fat_name and fill_gaps:
            gaps = interior & ~claimed & ~clean
            filled = int(np.count_nonzero(gaps))
            clean |= gaps
        claimed |= clean
        if paired_airway and name == "Air":
            trachea = clean & trachea_candidate
            clean &= ~trachea_candidate
            airway_fingerprints["Trachea"] = fingerprint(trachea)
            airway_fingerprints["Air"] = fingerprint(clean)
            store("Trachea", trachea, trachea_candidate)
            report["classes"]["Trachea"] = {"voxels": int(np.count_nonzero(trachea))}
            del trachea_candidate, trachea
        store(name, clean, original)
        report["classes"][name] = {"voxels": int(np.count_nonzero(clean)),
                                   "overlapping_candidates": overlap, "residual_fill_added": filled,
                                   "outside_candidates_removed": int(np.count_nonzero(mask & ~domain)) if not without_body else 0,
                                   "small_air_islands_removed": removed_islands,
                                   "small_air_voxels_removed": removed_air_voxels,
                                   "common_small_islands_removed": common_removed_islands,
                                   "common_small_voxels_removed": common_removed_voxels}

    # Keep removed-bed/support as a diagnostic outside the final solid domain.
    if diagnostic_name in names and diagnostic_name not in locked:
        support = load(diagnostic_name)
        if np.any(support & domain):
            store(diagnostic_name, support & ~domain)

    # Never use the preflight snapshots for verification. Changes to a shared
    # Slicer labelmap can affect a different segment, including a skipped one.
    protected_bits.clear()
    if commit_pending is not None:
        start = perf_counter()
        writes += commit_pending(update)
        write_seconds += perf_counter() - start
    assignment_done = perf_counter()
    reads_before_audit = reads
    seen = np.zeros(interior.shape, dtype=bool)
    conflicts = {}
    for name in priority:
        if name not in names:
            continue
        mask = load(name)
        if name in stored_fingerprints and fingerprint(mask) != stored_fingerprints[name]:
            raise RuntimeError("Stored segment differs from ownership result: " + name)
        if name in unchanged:
            expected = unchanged[name]
            changed = np.any(mask) if expected is None else fingerprint(mask) != expected
            if changed:
                raise RuntimeError("Unmodified segment changed during storage: " + name)
        if name in airway_fingerprints and fingerprint(mask) != airway_fingerprints[name]:
            raise RuntimeError("Airway segment changed during storage: " + name)
        # Island cleanup exemptions never exempt a class or later classes from ownership.
        overlap = int(np.count_nonzero(seen & mask))
        if overlap:
            conflicts[name] = overlap
            report["overlap_voxels"] += overlap
        report["outside_voxels"] += int(np.count_nonzero(mask & ~domain))
        seen |= mask
    report["unassigned_voxels"] = int(np.count_nonzero(domain & ~seen))
    report["protected_segments"] = sorted(locked)
    report["effective_priority"] = priority
    for name, expected in fingerprints.items():
        if fingerprint(load(name)) != expected:
            raise RuntimeError("Protected segment changed during processing: " + name)
    report["shell_changed_voxels"] = int(np.count_nonzero(load(body_name) ^ skin)) if not without_body else 0
    if diagnostic_name in names:
        overlap = int(np.count_nonzero(load(diagnostic_name) & seen))
        if overlap:
            conflicts[diagnostic_name] = overlap
            report["overlap_voxels"] += overlap
    if log_timing is not None:
        finished = perf_counter()
        log_timing(
            "Med3D ownership stages: preflight=%.3fs, assignment=%.3fs, readback audit=%.3fs, total=%.3fs"
            % (preflight_done - started, assignment_done - preflight_done,
               finished - assignment_done, finished - started))
        log_timing(
            "Med3D ownership breakdown (included above): reads=%d (%.3fs, %d audit reads), "
            "writes=%d (%.3fs), island cleanup=%.3fs, empty masks skipped=%d, "
            "identical writes skipped=%d, protected reads reused=%d"
            % (reads, read_seconds, reads - reads_before_audit, writes, write_seconds,
               cleanup_seconds, empty_skips, identical_skips, protected_hits))
    if report["shell_changed_voxels"]:
        raise RuntimeError("Preserved shell verification failed: %d changed voxels." % report["shell_changed_voxels"])
    if report["overlap_voxels"] or report["outside_voxels"] or (fill_gaps and report["unassigned_voxels"]):
        details = ["overlap=%d" % report["overlap_voxels"], "outside=%d" % report["outside_voxels"]]
        if fill_gaps:
            details.append("unassigned=%d" % report["unassigned_voxels"])
        if conflicts:
            details.append("overlaps with earlier classes: " + ", ".join(
                "%s=%d" % item for item in conflicts.items()))
        raise RuntimeError("Voxel partition failed: " + "; ".join(details) + ".")
    return report
