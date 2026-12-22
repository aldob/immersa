# Tests of immersa_harmony_tools.py on a synthetic Harmony 5.x archive (harmony_archive.py), in the order of its groups:
# reading an archive's metadata (and repairing a damaged index), finding archives below a folder, the same plates in
# Harmony 5.3's layout (group 1), the layout and its file, naming the fields, reading their planes and flatfield
# correction, the layout window's details line, Batch analyse's HarmonySource, writing fields, and the compile panel's
# helpers (Overwrite count, Threads, memory warning).
import csv
import os

import numpy as np
import pytest

import harmony_archive as A
from immersa import immersa_harmony_tools as H

GUID_A, GUID_B, GUID_T = (plate[0] for plate in A.PLATES)


@pytest.fixture(scope="module")
def plates(harmony_archive):  # the archive's plates, read without flatfield, and the warnings
    return H.read_archive(harmony_archive[0])


def read_rows(path):  # a .csv file's rows
    with open(path, newline="", encoding="utf-8-sig") as file:
        return list(csv.reader(file))


def write_rows(path, rows):  # a .csv file from rows, as Excel's "CSV UTF-8" saves it (with a byte order mark)
    with open(path, "w", newline="", encoding="utf-8-sig") as file:
        csv.writer(file).writerows(rows)


# ------------------------------------------------------------------------------------------------ archive metadata
def test_read_archive(harmony_archive, plates):  # plates, wells, fields, channels, planes, voxel size, plate size
    plates, warnings = plates
    assert [p.guid for p in plates] == sorted(p[0] for p in A.PLATES)
    by_name = {p.name: p for p in plates}
    for guid, name, wells, n_times, _, size, measured in A.PLATES:
        plate = by_name[name]
        assert plate.guid == guid and plate.wells == sorted(wells)
        assert plate.field_ids == {w: list(range(1, n + 1)) for w, n in wells.items()}
        assert plate.channel_ids == [1, 2] and plate.channel_names == list(A.CHANNELS.values())
        assert plate.plane_ids == list(range(1, A.SHAPE[0] + 1)) and plate.time_ids == list(range(1, n_times + 1))
        assert np.allclose(plate.voxel_size, [A.PIXEL_M * 1e6, A.PIXEL_M * 1e6, A.Z_STEP_M * 1e6])
        assert plate.flatfield == {} and plate.measured == (measured or "")
        assert (plate.rows, plate.columns) == (size or (3, 4))  # no size in the index: the smallest standard plate
    # files aren't listed: the plane deleted is only found missing when it is read
    assert warnings == ["Plate Plate A: 2 wells have fewer than 2 fields (r02c01, r02c02)"]
    plate_b = by_name["Plate B"]
    missing = [path for path in plate_b.images.values() if not os.path.exists(path)]
    assert len(missing) == 1 and os.path.dirname(missing[0]).endswith("0203")  # its well folder, from the URL
    assert plate_b.images_dir == os.path.join(harmony_archive[0], "hs", GUID_B, "images")


def test_plate_size():  # the index's size if it holds the wells, else the smallest standard plate that does
    assert H._plate_size({"r01c01": [1]}, "16", "24") == (16, 24)
    assert H._plate_size({"r09c01": [1]}, "8", "12") == (16, 24)  # a well outside the index's size
    assert H._plate_size({"r02c05": [1]}, None, None) == (4, 6)
    assert H._plate_size({"r40c60": [1]}, None, None) == (40, 60)  # bigger than any standard plate


def test_archive_root(harmony_archive, plates, tmp_path):  # the archive, hs or a measurement folder; anything else
    archive = harmony_archive[0]
    hs = os.path.join(archive, "hs")
    measurement = os.path.join(hs, GUID_B)
    assert H.archive_root(archive) == H.archive_root(hs) == H.archive_root(measurement) == archive
    assert H.find_archives(archive) == H.find_archives(hs) == [archive]
    assert H.find_archives(measurement) == [measurement]
    from_hs, _ = H.read_archive(hs)
    assert [p.guid for p in from_hs] == [p.guid for p in plates[0]]
    assert all(p.archive == archive for p in from_hs)
    one, _ = H.read_archive(measurement)  # one measurement folder: that plate only
    assert [p.guid for p in one] == [GUID_B]
    assert H.read_archive(str(tmp_path)) == ([], [])  # not an archive: no plates
    assert H.archive_root(str(tmp_path)) == str(tmp_path)
    assert all(H.looks_like_archive(f) for f in (archive, hs, measurement))
    assert not H.looks_like_archive(str(tmp_path)) and not H.looks_like_archive(os.path.join(measurement, "images"))


def test_unusable_measurements(tmp_path):  # measurements found but not usable: the reasons
    for guid, kw, index in [("a-1-2", '{"OBJECTTYPE": "MEASUREMENT", "PLATENAME": "No index"}', None),
                            ("b-1-2", "not json", None),
                            ("c-1-2", '{"OBJECTTYPE": "MEASUREMENT", "PLATENAME": "Bad index"}', "<Images><Image>"),
                            ("d-1-2", '{"OBJECTTYPE": "MEASUREMENT", "PLATENAME": "Empty"}', "<Images/>")]:
        os.makedirs(tmp_path / "hs" / guid / "images")
        (tmp_path / "hs" / guid / f"{guid[:3]}.kw.txt").write_text("Version 1\n" + kw)
        if index is not None:
            (tmp_path / "hs" / guid / "images" / "Index.xml").write_text(index)
    plates, warnings = H.read_archive(str(tmp_path))
    assert plates == [] and len(warnings) == 4
    assert warnings[0] == "Plate No index (a-1-2): no images/index.xml, so it is skipped"
    assert warnings[1] == "b-1.kw.txt in b-1-2 couldn't be read, so this measurement is skipped"
    assert "couldn't be read (ParseError" in warnings[2] and warnings[3].endswith("lists no images, so it is skipped")


def test_unreadable_measurement(harmony_archive, tmp_path, monkeypatch):  # skipped with a warning; the rest read
    A.copy_metadata(harmony_archive[0], tmp_path)
    kw = next(name for name in os.listdir(tmp_path / "hs" / GUID_A) if name.endswith(".kw.txt"))
    (tmp_path / "hs" / GUID_A / kw).write_bytes(b"\xff\xfe not text")  # not UTF-8: the kw.txt's warning
    real_iterparse = H.ET.iterparse

    def iterparse(path, *args, **kwargs):  # Plate B's index.xml can't be opened (e.g. no permission on a share)
        if os.path.basename(os.path.dirname(os.path.dirname(path))) == GUID_B:
            raise PermissionError("no permission")
        return real_iterparse(path, *args, **kwargs)

    monkeypatch.setattr(H.ET, "iterparse", iterparse)
    plates, warnings = H.read_archive(str(tmp_path))
    assert [p.guid for p in plates] == [GUID_T]
    assert any(f"in {GUID_A} couldn't be read" in w for w in warnings)
    assert any(w.startswith(f"Measurement {GUID_B} couldn't be read (PermissionError") for w in warnings)


def test_cache(harmony_archive):  # a measurement is read once while its files are unchanged
    measurement = os.path.join(harmony_archive[0], "hs", GUID_A)
    first, _ = H.read_archive(measurement)
    again, _ = H.read_archive(measurement)
    assert again[0] is first[0]  # the same Plate: not read again
    index = os.path.join(measurement, "images", "Index.xml")
    stat = os.stat(index)
    os.utime(index, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10 ** 9))  # changed: read again
    changed, _ = H.read_archive(measurement)
    assert changed[0] is not first[0] and changed[0].wells == first[0].wells
    with_flatfield, _ = H.read_archive(measurement, flatfield=True)  # a copy with profiles: the cached one unchanged
    assert with_flatfield[0].flatfield and not changed[0].flatfield


def test_damaged_index(harmony_archive, tmp_path):  # data after an index's end: found, repaired, the original kept
    indexes = A.copy_metadata(harmony_archive[0], tmp_path)
    expected, _ = H.read_archive(str(tmp_path))
    whole = open(indexes[GUID_B], "rb").read()
    old_tail = b't="m">-0.0012</PositionX>\r\n    </Image>\r\n  </Images>\r\n</EvaluationInputData>'
    damaged = whole + old_tail  # written over a longer file without being cut to its new length
    open(indexes[GUID_B], "wb").write(damaged)
    time_index = open(indexes[GUID_T], "rb").read()
    open(indexes[GUID_T], "wb").write(time_index + b"\0" * 300)  # zeros after it
    plates, warnings = H.read_archive(str(tmp_path))
    assert [p.guid for p in plates] == [GUID_A]
    found = [w for w in warnings if isinstance(w, H.DamagedIndex)]
    assert [(w.path, w.end, w.extra, w.name, w.guid) for w in found] == [
        (indexes[GUID_B], len(whole), len(old_tail), "Plate B", GUID_B),
        (indexes[GUID_T], len(time_index), 300, "Time", GUID_T)]
    assert f"has {len(old_tail)} bytes of data after its end" in found[0] and "offers to repair" in found[0]
    for warning in found:
        assert H.repair_index(warning) == warning.path + ".damaged"
    assert open(indexes[GUID_B], "rb").read() == whole  # cut at its end; the original kept as it was
    assert open(indexes[GUID_B] + ".damaged", "rb").read() == damaged
    plates, warnings = H.read_archive(str(tmp_path))
    assert [(p.guid, p.wells, p.field_ids) for p in plates] == [(p.guid, p.wells, p.field_ids) for p in expected]
    assert not any(isinstance(w, H.DamagedIndex) for w in warnings)
    assert not [name for name in os.listdir(os.path.dirname(indexes[GUID_B])) if name.endswith(".part")]
    # damaged again: the earlier original isn't overwritten
    open(indexes[GUID_B], "wb").write(damaged)
    warning = next(w for w in H.read_archive(str(tmp_path))[1] if isinstance(w, H.DamagedIndex))
    assert H.repair_index(warning) == indexes[GUID_B] + ".damaged.2"


def test_damaged_index_not_repaired(harmony_archive, tmp_path):  # other damage isn't offered; a changed file refused
    indexes = A.copy_metadata(harmony_archive[0], tmp_path)
    whole = open(indexes[GUID_A], "rb").read()
    for broken in (whole[:len(whole) // 2],  # cut short: the end is lost
                   whole.replace(b"<Row>", b"<Row x=>", 1) + b"junk",  # bad within the document
                   whole.replace(b"</EvaluationInputData>", b"")):  # no end
        open(indexes[GUID_A], "wb").write(broken)
        _, warnings = H.read_archive(str(tmp_path))
        assert not any(isinstance(w, H.DamagedIndex) for w in warnings)
        assert any("couldn't be read (ParseError" in w for w in warnings)
    open(indexes[GUID_A], "wb").write(whole + b"\r\n  \r\n")  # only white space after its end: not damaged
    assert GUID_A in [p.guid for p in H.read_archive(str(tmp_path))[0]]
    open(indexes[GUID_A], "wb").write(whole + b"junk")
    warning = next(w for w in H.read_archive(str(tmp_path))[1] if isinstance(w, H.DamagedIndex))
    open(indexes[GUID_A], "ab").write(b"more")  # changed since it was checked: left as it is
    with pytest.raises(ValueError, match="changed since it was checked"):
        H.repair_index(warning)
    assert open(indexes[GUID_A], "rb").read() == whole + b"junkmore"
    assert sorted(os.listdir(os.path.dirname(indexes[GUID_A]))) == ["Index.xml"]


def test_cross_check_warnings(plates):  # the kw.txt's counts against the index
    plate = next(p for p in plates[0] if p.name == "Plate A")
    keywords = {"MEASWELLS": 5, "FIELDS": 2, "PLANES": A.SHAPE[0], "TIMEPOINTS": 1, "CHANNEL": ["a", "b", "c"]}
    warnings = H._cross_check(keywords, plate)
    assert warnings == ["Plate Plate A: the index lists 4 wells but the kw.txt says 5",
                        "Plate Plate A: the index lists 2 channels but the kw.txt says 3",
                        "Plate Plate A: 2 wells have fewer than 2 fields (r02c01, r02c02)"]


def test_flatfield_profiles(harmony_archive):  # read from the flatfieldcorrection folder, keyed by ChannelID
    plates, warnings = H.read_archive(harmony_archive[0], flatfield=True)
    for plate in plates:
        assert sorted(plate.flatfield) == [1, 2]
        profile = plate.flatfield[2]
        assert profile["Channel"] == 2.0 and profile["ChannelName"] == "Alexa 488"
        assert profile["Background"]["Mean"] == 100.0 and profile["Foreground"]["Profile"] == {"Type": "Identity"}
        assert profile["Background"]["Profile"]["Coefficients"] == [[1.0], [0.05, -0.04], [-0.1, 0.02, -0.08]]


def test_flatfield_from_index(plates, tmp_path):  # with no flatfieldcorrection folder: the index's profile texts
    plate = H.replace(plates[0][0], flatfield_texts={2: A.FLATFIELD.replace("CHANNEL_ID", "2")})
    assert H._flatfield_texts(str(tmp_path), plate) == plate.flatfield_texts
    with_profiles, warnings = H._flatfield_profiles(str(tmp_path), plate)
    assert list(with_profiles.flatfield) == [2] and warnings == []


def test_parse_profile_text():  # Harmony's {Key: value} text: nesting, numbers and strings, and bad text
    value, end = H._parse_profile_text("{A: 1.5, B: [2, x y], C: {D: Acapella:2013}}")
    assert value == {"A": 1.5, "B": [2.0, "x y"], "C": {"D": "Acapella:2013"}}
    assert H._parse_flatfield_profile("{A: [1, 2}") is None and H._parse_flatfield_profile("{A: 1") is None


# ------------------------------------------------------------------------------------------------ finding archives
def second_archive(harmony_archive, folder, mark):  # the archive's metadata (no planes), GUIDs starting mark -> GUIDs
    A.copy_metadata(harmony_archive[0], str(folder))
    for guid, *_ in A.PLATES:
        os.rename(folder / "hs" / guid, folder / "hs" / (mark + guid[1:]))  # (its kw.txt is found by its ending)
    return sorted(mark + guid[1:] for guid, *_ in A.PLATES)


def test_find_archives(harmony_archive, tmp_path):  # every archive down to 5 folders below; archives not searched
    hs = os.path.join(harmony_archive[0], "hs")
    exp = tmp_path / "exp"
    run = exp / "rep1" / "run1"  # 2 folders below: the synthetic archive
    os.makedirs(run)
    os.symlink(hs, run / "hs")
    rep2 = second_archive(harmony_archive, exp / "rep2", "0")  # 1 folder below: another archive
    deep = exp / "a" / "b" / "c" / "d"
    e = second_archive(harmony_archive, deep / "e", "1")  # 5 folders below: found
    second_archive(harmony_archive, deep / "e" / "f", "2")  # inside an archive folder: not searched
    second_archive(harmony_archive, deep / "x" / "y", "3")  # 6 folders below: not searched
    for skipped in (".hidden", "images"):  # hidden and images folders: not searched
        second_archive(harmony_archive, exp / skipped, "4")
    (exp / "notes.txt").write_text("files don't matter")
    counts = []  # progress: (folders searched, archives found) as each folder is listed
    assert H.find_archives(str(exp), progress=lambda *c: counts.append(c)) == [str(deep / "e"), str(run),
                                                                             str(exp / "rep2")]  # path order
    assert [n for n, _ in counts] == list(range(1, len(counts) + 1)) and counts[-1][1] == 3
    assert H.archive_root(str(exp)) == str(exp)
    # the hint (Batch analyse, unticked) doesn't search: an archive down single subfolders only, not past a fork
    assert H.looks_like_archive(str(exp / "rep1")) and not H.looks_like_archive(str(exp))
    plates, warnings = H.read_archive(str(exp))
    assert [p.guid for p in plates] == e + sorted(p[0] for p in A.PLATES) + rep2  # archive, then GUID order
    assert [os.path.basename(p.archive) for p in plates] == ["e"] * 3 + ["run1"] * 3 + ["rep2"] * 3
    assert all("fewer than" in w for w in warnings)
    measurements, notes = H._measurements(str(exp))  # as an ArchiveChoice keeps them: read again with no search
    source = H.HarmonySource(str(exp), found=(measurements[:3], ["a note"]), flatfield=False)
    assert [p.guid for p in source.plates] == e and source.warnings[0] == "a note"
    # the same measurements in two archives: read once, from the first (in path order), with a warning
    both = tmp_path / "both"
    os.makedirs(both)
    os.symlink(exp / "rep2", both / "x")
    os.symlink(exp / "rep2", both / "y")
    plates, warnings = H.read_archive(str(both))
    assert [os.path.basename(p.archive) for p in plates] == ["x"] * 3
    copies = [w for w in warnings if w.startswith("Measurement ")]
    assert len(copies) == 3 and all(w.endswith("so the second copy is skipped") for w in copies)


def test_find_archives_unlistable(harmony_archive, tmp_path, monkeypatch):  # a folder that can't be listed: skipped
    exp = tmp_path / "exp"
    second_archive(harmony_archive, exp / "rep1", "0")
    os.makedirs(exp / "locked" / "images")  # looks like a measurement, so it is listed (for a .kw.txt): that fails
    real_listdir = os.listdir

    def listdir(path):  # the locked folder can't be listed (e.g. no permission on a share)
        if os.path.basename(path) == "locked":
            raise PermissionError("no permission")
        return real_listdir(path)

    monkeypatch.setattr(H.os, "listdir", listdir)
    assert H.find_archives(str(exp)) == [str(exp / "rep1")]  # rep1, after it in the same folder, still found


def test_hs_other_entries(harmony_archive, tmp_path):  # hs's measurement folders only: files and hidden folders skipped
    A.copy_metadata(harmony_archive[0], str(tmp_path))
    hs = tmp_path / "hs"
    for name in (".DS_Store", f"._{GUID_A}", "Icon\r", "r01c01_Plate A_1.tiff", "harmony_compile_log_1.txt"):
        (hs / name).write_bytes(b"")  # a Mac's files on a shared drive, and files compiled into hs by 0.2.9
    os.makedirs(hs / ".TemporaryItems" / "images")
    (hs / ".TemporaryItems" / "x.kw.txt").write_text("{}")
    measurements, warnings = H._measurements(str(tmp_path))
    assert [os.path.basename(m) for m in measurements] == sorted(p[0] for p in A.PLATES) and not warnings


# ------------------------------------------------------------------------------------------------ harmony 5.3
@pytest.fixture(scope="module")
def plates_53(harmony_archive_53):  # the 5.3 archive's plates, read without flatfield, and the warnings
    return H.read_archive(harmony_archive_53[0])


def test_read_archive_53(harmony_archive_53, plates, plates_53):  # as the 5.x archive's plates; no kw.txt: the index's
    archive = harmony_archive_53[0]
    plates_53, warnings = plates_53
    by_guid = {p.guid: p for p in plates[0]}
    assert [p.guid for p in plates_53] == [GUID_A, GUID_B, GUID_T]  # the index's MeasurementIDs, in folder order
    for plate in plates_53:
        old = by_guid[plate.guid]
        for field in ("name", "wells", "field_ids", "channel_ids", "channel_names", "plane_ids", "time_ids",
                      "voxel_size", "time_offsets", "rows", "columns", "measured"):
            assert getattr(plate, field) == getattr(old, field), field
        assert os.path.basename(plate.images_dir) == "Images"
        relative = {key: os.path.relpath(path, plate.images_dir) for key, path in plate.images.items()}
        assert relative == {key: os.path.relpath(path, old.images_dir) for key, path in old.images.items()}
        assert plate.archive == archive and plate.experiment == os.path.basename(archive)  # the folder holding it
        assert plate.magnification == "63" and plate.data_size is None  # the index's ObjectiveMagnification; no size
    assert warnings == ["Plate Plate A: 2 wells have fewer than 2 fields (r02c01, r02c02)"]  # the index's own checks


def test_find_archives_53(harmony_archive, harmony_archive_53, tmp_path):  # plate folders; both layouts in one folder
    archive = harmony_archive_53[0]
    folders = [A.measurement_folder(archive, plate, "5.3") for plate in A.PLATES]
    assert [H._measurement_format(f) for f in folders] == ["5.3"] * 3
    assert H._measurement_format(os.path.join(harmony_archive[0], "hs", GUID_A)) == "5.x"
    os.makedirs(tmp_path / "plain" / "Images")  # an Images folder with no index: not a measurement
    assert H._measurement_format(archive) is H._measurement_format(str(tmp_path / "plain")) is None
    assert H.read_archive(str(tmp_path / "plain")) == ([], [])
    assert H.find_archives(archive) == folders  # each plate folder an archive of one measurement, in path order
    assert H.find_archives(folders[1]) == [folders[1]] and H.archive_root(folders[1]) == archive
    assert H.archive_root(archive) == archive and H.looks_like_archive(folders[1])
    one, _ = H.read_archive(folders[1])  # one plate folder: that plate only
    assert [p.guid for p in one] == [GUID_B]
    mixed = tmp_path / "mixed"
    old = second_archive(harmony_archive, mixed / "old", "0")  # a 5.x archive (other GUIDs)
    os.symlink(archive, mixed / "new")  # the 5.3 plate folders, a folder further down
    plates, warnings = H.read_archive(str(mixed))
    assert [p.guid for p in plates] == [GUID_A, GUID_B, GUID_T] + old  # path order: new, then old
    assert all("fewer than" in w for w in warnings)
    # a copy of a plate folder, renamed: read once (its GUID is its index's), with a warning
    copies = tmp_path / "copies"
    os.makedirs(copies)
    os.symlink(folders[0], copies / "a")
    os.symlink(folders[0], copies / "b renamed")
    plates, warnings = H.read_archive(str(copies))
    assert [p.guid for p in plates] == [GUID_A]
    assert warnings[-1] == (f"Measurement {GUID_A} is in both {copies / 'a'} and {copies / 'b renamed'}, so the "
                            f"second copy is skipped")


def test_flatfield_profiles_53(harmony_archive_53):  # read from the FFC_Profile folder (the index here has none)
    plates, warnings = H.read_archive(harmony_archive_53[0], flatfield=True)
    for plate in plates:
        assert sorted(plate.flatfield) == [1, 2] and not plate.flatfield_texts
        assert plate.flatfield[2]["ChannelName"] == "Alexa 488"
    assert not any("flatfield" in w for w in warnings)


def test_harmony_source_53(harmony_archive_53):  # the fields as images, named and read as the 5.x archive's
    archive, stacks = harmony_archive_53
    source = H.HarmonySource(archive, flatfield=False)
    assert source.folder == archive
    assert [os.path.basename(p) for p in source.images] == FIELD_NAMES + ["r03c01_Time_t1_1.tiff",
                                                                          "r03c01_Time_t2_1.tiff"]
    image, notes = source.read(source.images[0])
    assert np.array_equal(image, stacks[(GUID_A, "r01c01", 1, 1)]) and notes == []
    _, notes = source.read(source.images[7])  # Plate B, field 2: one plane deleted
    assert len(notes) == 1 and notes[0].startswith("1 plane not found, read blank, e.g. ")


# ------------------------------------------------------------------------------------------------ layout
def test_names_and_labels():  # well names from parts, splitting names into parts, row labels, cleaning
    layout = H.Layout({"g": "P"}, {("g", "r01c01"): ["ctrl", "", "24h", ""], ("g", "r01c02"): [""] * 4}, set())
    assert H.well_name(layout, "g", "r01c01") == "ctrl_24h" and H.well_name(layout, "g", "r01c02") == "r01c02"
    assert H.split_name("a_b") == ["a", "b", "", ""] and H.split_name("a_b_c_d_e") == ["a", "b", "c", "d_e"]
    assert [H.row_label(r) for r in (1, 16, 26, 27, 32)] == ["A", "P", "Z", "AA", "AF"]
    assert [H._row_number(t) for t in ("A", "p", "AF", "1", "")] == [1, 16, 32, None, None]
    assert H.clean_name(' a/b:c*?"<>| ') == "a_b_c______"
    assert H.well_position("r02c11") == (2, 11) and H.well_id(2, 11) == "r02c11"


def test_write_layout(plates, tmp_path):  # a block per plate: title row, column numbers, a row per plate row
    layout = H.default_layout(plates[0])
    layout.parts[(GUID_A, "r01c02")] = ["drug", "1uM", "", ""]
    layout.excluded.add((GUID_A, "r02c02"))
    layout.plate_names[GUID_B] = "Plate A"
    H.write_layout(tmp_path / "layout.csv", layout, plates[0])
    rows = read_rows(tmp_path / "layout.csv")
    assert rows[0] == ["Plate", "Plate A", "Measurement", GUID_A]
    assert rows[1] == [""] + [str(c) for c in range(1, 13)]
    assert rows[2] == ["A", "r01c01", "drug_1uM"] + [""] * 10
    assert rows[3] == ["B", "r02c01", ""] + [""] * 10  # r02c02 excluded: empty
    assert rows[9] == ["H"] + [""] * 12 and rows[10] == []
    assert rows[11] == ["Plate", "Plate A", "Measurement", GUID_B] and len(rows[12]) == 25
    assert rows[12 + 2][3] == "r02c03"  # row B, column 3
    assert rows[12 + 16 + 2] == ["Plate", "Time", "Measurement", GUID_T]


def test_layout_round_trip(plates, tmp_path):  # a layout written and read back is the same
    layout = H.default_layout(plates[0])
    layout.parts[(GUID_A, "r01c01")] = ["ctrl", "", "24h", ""]  # an empty part in the middle: read back closed up
    layout.parts[(GUID_A, "r02c01")] = ["a", "b", "c", "d"]
    layout.excluded |= {(GUID_A, "r02c02"), (GUID_T, "r03c01")}
    layout.plate_names[GUID_B] = "Renamed, with a comma"
    H.write_layout(tmp_path / "layout.csv", layout, plates[0])
    read, warnings = H.read_layout(tmp_path / "layout.csv", plates[0])
    assert warnings == [] and read.plate_names == layout.plate_names and read.excluded == layout.excluded
    assert read.parts[(GUID_A, "r01c01")] == ["ctrl", "24h", "", ""]
    assert all(H.well_name(read, *key) == H.well_name(layout, *key) for key in layout.parts)


def test_layout_edited_by_hand(plates, tmp_path):  # cells edited: names, exclusions, text in wells not imaged
    H.write_layout(tmp_path / "layout.csv", H.default_layout(plates[0]), plates[0])
    rows = read_rows(tmp_path / "layout.csv")
    rows[0][1] = ""  # an empty plate name: Harmony's
    rows[2][1:3] = ["  ctrl ", "dmso/24h"]  # spaces trimmed; a / can't be in a file name
    rows[3] = ["B", "", ""]  # row B emptied and cut short (as Excel may save it): r02c01 and r02c02 excluded
    rows[4][5] = "stray"  # row C, column 5: not imaged
    title_b = next(i for i, row in enumerate(rows) if row[:1] == ["Plate"] and row[3] == GUID_B)
    del rows[title_b + 3]  # Plate B's row B left out: r02c03 has no cell
    write_rows(tmp_path / "edited.csv", rows)
    layout, warnings = H.read_layout(tmp_path / "edited.csv", plates[0])
    assert layout.plate_names[GUID_A] == "Plate A"
    assert H.well_name(layout, GUID_A, "r01c01") == "ctrl" and H.well_name(layout, GUID_A, "r01c02") == "dmso_24h"
    assert layout.parts[(GUID_A, "r01c01")] == ["ctrl", "", "", ""]
    assert layout.excluded == {(GUID_A, "r02c01"), (GUID_A, "r02c02")}
    assert H.well_name(layout, GUID_B, "r02c03") == "r02c03" and layout.parts[(GUID_B, "r02c03")] == [""] * 4
    assert warnings == ["layout: plate Plate A has text in 1 wells that weren't imaged, so it is ignored",
                        "layout: plate Plate B has no row or column for 1 imaged wells, so they keep their Harmony "
                        "names"]


def test_layout_other_plates(plates, tmp_path):  # blocks of other measurements, and plates with no block
    H.write_layout(tmp_path / "layout.csv", H.default_layout(plates[0]), plates[0])
    rows = read_rows(tmp_path / "layout.csv")
    blocks = [i for i, row in enumerate(rows) if row and row[0] == "Plate"]
    rows[blocks[1]][3] = "not-a-guid"
    write_rows(tmp_path / "other.csv", rows[:blocks[2]])  # Plate B's GUID changed, and Time's block left out
    layout, warnings = H.read_layout(tmp_path / "other.csv", plates[0])
    assert layout == H.default_layout(plates[0])
    assert warnings == ["layout: plate 'Plate B' (not-a-guid) isn't in this archive, so it is skipped",
                        f"layout: plate Plate B ({GUID_B}) has no block, so every well is used with its Harmony name",
                        f"layout: plate Time ({GUID_T}) has no block, so every well is used with its Harmony name"]


def test_layout_errors(plates, tmp_path):  # files that can't be used with the archive
    write_rows(tmp_path / "none.csv", [["Sample", "x"], ["A", "b"]])
    with pytest.raises(H.LayoutError, match="has no 'Plate' rows"):
        H.read_layout(tmp_path / "none.csv", plates[0])
    write_rows(tmp_path / "other.csv", [["Plate", "X", "Measurement", "not-a-guid"], ["", "1"], ["A", "w"]])
    with pytest.raises(H.LayoutError, match="has no plate of this archive"):
        H.read_layout(tmp_path / "other.csv", plates[0])
    with pytest.raises(H.LayoutError, match="couldn't be read"):
        H.read_layout(tmp_path / "missing.csv", plates[0])


# ------------------------------------------------------------------------------------------------ fields
FIELD_NAMES = ["r01c01_Plate A_1.tiff", "r01c01_Plate A_2.tiff", "r01c02_Plate A_1.tiff", "r01c02_Plate A_2.tiff",
               "r02c01_Plate A_1.tiff", "r02c02_Plate A_1.tiff", "r02c03_Plate B_1.tiff", "r02c03_Plate B_2.tiff",
               "r02c03_Plate B_3.tiff"]


def test_catalogue(plates):  # one Field per field (every timepoint), or per timepoint with split_timepoints
    fields = H.catalogue(plates[0])
    assert [f.name for f in fields] == FIELD_NAMES + ["r03c01_Time_1.tiff"]
    assert len(fields[-1].planes) == 2 and fields[0].profiles == []
    assert fields[0].channel_names == ["HOECHST 33342", "Alexa 488"]  # ChannelID order
    split = H.catalogue(plates[0], split_timepoints=True)
    assert [f.name for f in split][-2:] == ["r03c01_Time_t1_1.tiff", "r03c01_Time_t2_1.tiff"]
    assert all(len(f.planes) == 1 for f in split) and split[-1].offsets[0][0][0] == 60.0


def test_catalogue_with_layout(plates):  # names shared by wells and plates are numbered together; exclusions
    layout = H.default_layout(plates[0])
    for well in ("r01c01", "r02c01"):
        layout.parts[(GUID_A, well)] = ["ctrl", "", "", ""]
    layout.parts[(GUID_B, "r02c03")] = ["ctrl", "", "", ""]
    layout.plate_names[GUID_B] = "Plate A"  # Plate B's wells named with Plate A's
    layout.excluded |= {(GUID_A, "r01c02"), (GUID_T, "r03c01")}
    names = [f.name for f in H.catalogue(plates[0], layout)]
    assert names == ["ctrl_Plate A_1.tiff", "ctrl_Plate A_2.tiff", "ctrl_Plate A_3.tiff", "r02c02_Plate A_1.tiff",
                     "ctrl_Plate A_4.tiff", "ctrl_Plate A_5.tiff", "ctrl_Plate A_6.tiff"]
    assert H.layout_summary(plates[0], layout) == [("Plate A", "ctrl", 3, 6), ("Plate A", "r02c02", 1, 1)]
    assert H.layout_totals(plates[0], layout) == (2, 4, 7, 2)
    layout.excluded = set()
    assert H.layout_totals(plates[0], layout, split_timepoints=True) == (3, 6, 11, 0)  # the time series' 2 images


def test_read_field(harmony_archive, plates):  # the planes as written; the deleted plane blank and reported
    _, stacks = harmony_archive
    fields = H.catalogue(plates[0])
    maps = H.FlatfieldMaps()
    stack, missing = H.read_field(fields[0], maps)
    assert stack.dtype == np.uint16 and np.array_equal(stack[0], stacks[(GUID_A, "r01c01", 1, 1)]) and missing == []
    stack, missing = H.read_field(fields[-1], maps)  # both timepoints
    assert np.array_equal(stack, np.stack([stacks[(GUID_T, "r03c01", 1, t)] for t in (1, 2)]))
    stack, missing = H.read_field(fields[7], maps)  # Plate B, field 2: plane 3 of channel 2 deleted
    want = stacks[(GUID_B, "r02c03", 2, 1)].copy()
    want[1, 2] = 0
    assert np.array_equal(stack[0], want) and len(missing) == 1 and missing[0].endswith("p03-ch2sk1fk1fl1.tiff")
    # a plane the index doesn't list, and a field with none found
    fields[0].planes[0][1][4] = None
    stack, missing = H.read_field(fields[0], maps)
    assert missing == ["timepoint 1, channel Alexa 488, plane 5 is not listed in the index"]
    assert not stack[0, 1, 4].any()
    fields[0].planes = [[[None] * A.SHAPE[0]] * 2]
    with pytest.raises(FileNotFoundError):
        H.read_field(fields[0], maps)


def test_plane_finder(harmony_archive, plates):  # a plane not where its URL says is found by name in its images folder
    _, stacks = harmony_archive
    field = H.catalogue(plates[0])[6]  # Plate B, field 1: planes in a well folder
    field.planes = [[[os.path.join(field.images_dir, os.path.basename(p)) for p in channel] for channel in timepoint]
                    for timepoint in field.planes]  # as an index whose URLs leave out the well folder
    with pytest.raises(FileNotFoundError):  # without a finder: none found
        H.read_field(field, H.FlatfieldMaps())
    finder = H.PlaneFinder()
    stack, missing = H.read_field(field, H.FlatfieldMaps(), finder)
    assert missing == [] and np.array_equal(stack[0], stacks[(GUID_B, "r02c03", 1, 1)])
    assert list(finder._listings) == [field.images_dir]  # listed once


def test_flatfield_correction(harmony_archive):  # raw - Mean * (B - 1) with a background profile only
    _, stacks = harmony_archive
    plates, _ = H.read_archive(harmony_archive[0], flatfield=True)
    fields = H.catalogue(plates, flatfield=True)
    stack, _ = H.read_field(fields[0], H.FlatfieldMaps())
    raw = stacks[(GUID_A, "r01c01", 1, 1)].astype(np.float64)
    # the background profile worked out here: x and y from -0.5 to 0.5 across the 512 x 512 image
    x = (np.arange(512) - 255.5) / 512
    y = x[:, None]
    b_map = 1.0 + 0.05 * x - 0.04 * y - 0.1 * x ** 2 + 0.02 * x * y - 0.08 * y ** 2
    want = np.clip(np.rint(raw - 100.0 * (b_map - 1)), 0, 65535).astype(np.uint16)
    assert stack.dtype == np.uint16 and np.array_equal(stack[0], want)
    assert H._polynomial_map({"Type": "Identity"}, (4, 4)) is None


# ------------------------------------------------------------------------------------------------ layout window
def test_plate_details(plates):  # experiment, magnification, fields, z, channels, date, size: shared, else ranges
    plates, _ = plates
    by_name = {p.name: p for p in plates}
    plate_a = by_name["Plate A"]  # 12 files per field (2 channels x 6 planes), 6 fields
    assert (plate_a.experiment, plate_a.magnification, plate_a.data_size) == (A.EXPERIMENT, "63", 72 * A.FILE_SIZE)
    text, channels = H.plate_details([plate_a])
    assert text == f"{A.EXPERIMENT}  \u00b7  63x  \u00b7  2 fields  \u00b7  z=6  \u00b7  2026-12-01  \u00b7  43 MB"
    assert channels == "Channels: HOECHST 33342, Alexa 488"  # a line of their own
    time = by_name["Time"]  # no EXPERIMENT, MAGNIFICATION or __IMAGEFILESIZE: the archive folder's name, the rest out
    assert (time.experiment, time.magnification, time.data_size) == ("archive", "", None)
    assert H.plate_details([time])[0].split(H.SEPARATOR) == ["archive", "1 field", "z=6"]
    text, channels = H.plate_details(plates)  # Plate B has 3 fields (36 files); sizes added up (Time's unknown)
    assert text.split(H.SEPARATOR) == ["2 experiments", "63x", "1-3 fields", "z=6", "2026-12-01 to 2026-12-02",
                                       "65 MB"]
    assert channels == "Channels: HOECHST 33342, Alexa 488"
    other = H.replace(time, plane_ids=[1], channel_names=["DAPI"], magnification="20", data_size=10 ** 12)
    text, channels = H.plate_details([plate_a, other])
    assert text.split(H.SEPARATOR) == ["2 experiments", "20x, 63x", "1-2 fields", "z=1-6", "2026-12-01", "1 TB"]
    assert channels == "Channels: various"
    assert [H.size_text(n) for n in (0, 999, 999_600, 34382691856, 4.2e15)] == ["0 bytes", "999 bytes", "1 MB",
                                                                               "34 GB", "4200 TB"]


# ------------------------------------------------------------------------------------------------ harmony source
def test_harmony_source(harmony_archive, tmp_path):  # the fields as images: paths, names, samples, read
    from immersa import immersa_pipeline_tools as P
    archive, stacks = harmony_archive
    source = H.HarmonySource(os.path.join(archive, "hs"), flatfield=False)  # hs: tables still go in the archive folder
    assert source.folder == archive
    assert [os.path.basename(p) for p in source.images] == FIELD_NAMES + ["r03c01_Time_t1_1.tiff",
                                                                          "r03c01_Time_t2_1.tiff"]
    assert all(os.path.dirname(p) == archive and not os.path.exists(p) for p in source.images)
    assert [P.sample_name(p)[0] for p in source.images[-3:]] == ["r02c03_Plate B", "r03c01_Time_t1", "r03c01_Time_t2"]
    image, notes = source.read(source.images[0])
    assert image.shape == (2,) + A.SHAPE and np.array_equal(image, stacks[(GUID_A, "r01c01", 1, 1)]) and notes == []
    assert np.array_equal(source.read(source.images[-1])[0], stacks[(GUID_T, "r03c01", 1, 2)])
    _, notes = source.read(source.images[7])  # Plate B, field 2: one plane deleted
    assert len(notes) == 1 and notes[0].startswith("1 plane not found, read blank, e.g. ")
    assert source.notes[:3] == [f"Harmony archive: {archive}", "Layout: none (every well, Harmony's names)",
                                "Flatfield correction: off"]
    assert source.notes[3:] == ["Warning: " + w for w in source.warnings] and len(source.warnings) == 1


def test_harmony_source_layout(harmony_archive, plates, tmp_path):  # a layout: wells excluded and renamed
    archive, stacks = harmony_archive
    layout = H.default_layout(plates[0])
    layout.excluded = {(plate.guid, well) for plate in plates[0] for well in plate.wells} - {(GUID_A, "r01c02")}
    layout.parts[(GUID_A, "r01c02")] = ["drug", "", "", ""]
    H.write_layout(tmp_path / "layout.csv", layout, plates[0])
    source = H.HarmonySource(archive, str(tmp_path / "layout.csv"), flatfield=True)
    assert [os.path.basename(p) for p in source.images] == ["drug_Plate A_1.tiff", "drug_Plate A_2.tiff"]
    assert source.notes[1:3] == [f"Layout: {tmp_path / 'layout.csv'}", "Flatfield correction: on"]
    image, _ = source.read(source.images[1])
    raw = stacks[(GUID_A, "r01c02", 2, 1)]
    assert image.shape == raw.shape and not np.array_equal(image, raw)  # flatfield corrected
    assert np.abs(image.astype(int) - raw).max() < 30
    with open(tmp_path / "bad.csv", "w") as file:
        file.write("not,a,layout\n")
    with pytest.raises(H.LayoutError):
        H.HarmonySource(archive, str(tmp_path / "bad.csv"))


def test_harmony_source_not_an_archive(tmp_path):  # a folder with no Harmony 5.x measurement; one not usable
    with pytest.raises(H.ArchiveError, match="Harmony 4.x archives are not supported"):
        H.HarmonySource(str(tmp_path))
    os.makedirs(tmp_path / "hs" / "a-1-2" / "images")
    (tmp_path / "hs" / "a-1-2" / "a-1.kw.txt").write_text('Version\n{"OBJECTTYPE": "MEASUREMENT", "PLATENAME": "P"}')
    with pytest.raises(H.ArchiveError, match="not used: Plate P .a-1-2.: no images/index.xml"):
        H.HarmonySource(str(tmp_path))


# ------------------------------------------------------------------------------------------------ writing fields
def test_write_field(harmony_archive, plates, tmp_path):  # an OME-TIFF per field: its planes, compression, metadata
    import tifffile
    from immersa import immersa_pipeline_tools as P
    _, stacks = harmony_archive
    fields = H.catalogue(plates[0])
    maps = H.FlatfieldMaps()
    for field in fields:
        H.write_field(field, str(tmp_path / field.name), maps)
    assert sorted(os.listdir(tmp_path)) == sorted(f.name for f in fields)  # no temporary files left
    path = str(tmp_path / "r01c01_Plate A_1.tiff")
    with tifffile.TiffFile(path) as tif:
        assert tif.is_ome and tif.series[0].axes == "CZYX"  # the length 1 T axis dropped when read
        page = tif.pages[0]  # (every page is written alike)
        assert page.compression == tifffile.COMPRESSION.ADOBE_DEFLATE and page.predictor == 1  # zlib, no predictor
        ome = tif.ome_metadata
    assert np.array_equal(tifffile.imread(path), stacks[(GUID_A, "r01c01", 1, 1)])
    assert 'Name="HOECHST 33342"' in ome and 'Name="Alexa 488"' in ome and "Color=" not in ome  # no colours
    assert 'PhysicalSizeX="0.299' in ome and 'PhysicalSizeZ="1.0"' in ome and 'PhysicalSizeZUnit="µm"' in ome
    assert '<Plane TheC="1" TheZ="2" TheT="0" DeltaT="0.7" DeltaTUnit="s"/>' in ome
    with tifffile.TiffFile(str(tmp_path / "r03c01_Time_1.tiff")) as tif:  # the time series: 5D
        assert tif.series[0].axes == "TCZYX" and 'TimeIncrement="60.0"' in tif.ome_metadata
    # Batch analyse reads a compiled file as (channel, z, y, x), and takes its well as the sample
    assert np.array_equal(P.read_image(path, None), stacks[(GUID_A, "r01c01", 1, 1)])
    assert P.sample_name(path) == ("r01c01_Plate A", 1)


def test_compiled_2d_and_time_series(harmony_archive, plates, tmp_path):  # read by Batch analyse by their axes
    from immersa import immersa_pipeline_tools as P
    _, stacks = harmony_archive
    fields = H.catalogue(plates[0])
    one_plane = fields[0]  # r01c01 field 1, cut to its plane 3: a 2D field with 2 channels, read back as (C, Y, X)
    one_plane.planes = [[channel[2:3] for channel in timepoint] for timepoint in one_plane.planes]
    one_plane.offsets = [[channel[2:3] for channel in timepoint] for timepoint in one_plane.offsets]
    H.write_field(one_plane, str(tmp_path / "flat_Plate A_1.tiff"), H.FlatfieldMaps())
    H.write_field(fields[-1], str(tmp_path / "r03c01_Time_1.tiff"), H.FlatfieldMaps())
    images = P.list_images(str(tmp_path))
    assert [os.path.basename(p) for p in images] == ["flat_Plate A_1.tiff", "r03c01_Time_1.tiff [t1]",
                                                     "r03c01_Time_1.tiff [t2]"]
    flat = P.read_image(images[0], None)
    assert flat.shape == (2, 1, 512, 512) and np.array_equal(flat[:, 0], stacks[(GUID_A, "r01c01", 1, 1)][:, 2])
    assert np.array_equal(P.read_image(images[2], None), stacks[(GUID_T, "r03c01", 1, 2)])  # compressed: read whole
    assert [P.sample_name(p) for p in images[1:]] == [("r03c01_Time_t1", 1), ("r03c01_Time_t2", 1)]


# ------------------------------------------------------------------------------------------------ compile panel
def test_files_there(tmp_path):  # Compile!'s Overwrite popup: names compared as macOS and Windows compare them
    import unicodedata
    for name in ("ctrl_Plate A_1.tiff", unicodedata.normalize("NFD", "Café_Plate A_1.tiff"), "notes.txt"):
        (tmp_path / name).write_bytes(b"")  # (é as e + an accent, as macOS HFS+ and SMB shares can list it)
    names = ["CTRL_plate a_1.tiff", "Café_Plate A_1.tiff", "ctrl_Plate A_2.tiff"]
    assert H._files_there(str(tmp_path), names) == 2


@pytest.mark.parametrize("cpus, start", [(1, 1), (2, 1), (4, 2), (8, 4), (9, 5), (12, 8), (32, 28), (None, 1)])
def test_thread_counts(monkeypatch, cpus, start):  # half the CPUs up to 8 of them; above 8, all but 4
    monkeypatch.setattr(os, "process_cpu_count", lambda: cpus, raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: cpus)
    assert H.thread_counts() == (cpus or 1, start)


@pytest.mark.parametrize("free, warned", [(0.05, True), (0.099, True), (0.1, False), (0.6, False)])
def test_memory_warning(monkeypatch, free, warned):  # a warning only below LOW_MEMORY (10%) of the memory free
    psutil = pytest.importorskip("psutil")
    total = 16 * 2 ** 30
    monkeypatch.setattr(psutil, "virtual_memory", lambda: type("Memory", (), {"available": free * total,
                                                                                  "total": total})())
    warning = H.memory_warning("images")
    assert (warning is not None) == warned
    if warned:
        assert f"{free * 16:.1f} GB of 16 GB free" in warning and "images fail" in warning


def test_memory_warning_unknown(monkeypatch):  # psutil can't read the memory: no warning
    psutil = pytest.importorskip("psutil")
    def fails():  # stands in for psutil.virtual_memory: can't read the memory
        raise OSError("can't read")
    monkeypatch.setattr(psutil, "virtual_memory", fails)
    assert H.memory_warning() is None
