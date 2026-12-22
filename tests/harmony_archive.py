# A synthetic Harmony 5.x archive for the tests, laid out as Harmony exports one:
#   <archive>/hs/<GUID>/<GUID without its last section>.kw.txt
#   <archive>/hs/<GUID>/images/Index.xml
#   <archive>/hs/<GUID>/images/[<well folder>/]r01c01f01p01-ch1sk1fk1fl1.tiff, ...
#   <archive>/hs/<GUID>/flatfieldcorrection/flatfield.xml
# or as Harmony 5.3 does (immersa_harmony_tools.py, group 1): the same plates, no kw.txt, their GUIDs in the index:
#   <archive>/<plate name>__<start time>-Measurement 1/Images/Index.xml, and its planes as above
#   <archive>/<plate name>__<start time>-Measurement 1/FFC_Profile/FFC_Profile_Measurement 1.xml
#   <archive>/<plate name>__<start time>-Measurement 1/Assaylayout/Unnamed.xml
# Each field's planes are a make_image (conftest.py) stack: ChannelID 1 its nuclei channel, ChannelID 2 its foci.
#   make_harmony_archive(root, layout)          writes the archive ('5.x' or '5.3') and returns what it holds
#                                               (PLATES, and the stacks written)
#   measurement_folder(archive, plate, layout)  a PLATES entry's measurement folder in such an archive
#   copy_metadata(archive, dest)                copies a 5.x archive's kw.txt and Index.xml (no planes), e.g. to
#                                               damage them
import json
import os
import shutil

from conftest import make_image

SHAPE = (6, 512, 512)  # z, y, x of each field: smaller than a real 2160 x 2160 field, for speed
N_NUCLEI = 6
PIXEL_M = 2.99e-7  # pixel size in metres, as Harmony writes it
Z_STEP_M = 1e-6  # plane spacing in metres
CHANNELS = {1: "HOECHST 33342", 2: "Alexa 488"}  # ChannelID -> name
NAMESPACE = "http://www.perkinelmer.com/PEHH/HarmonyV5"
NAMESPACE_53 = "43B2A954-E3C3-47E1-B392-6635266B0DD3/HarmonyV7"  # Harmony 5.3's
START_53 = "2026-12-03T09_00_00"  # the start time in a 5.3 plate folder's name where PLATES gives none
EXPERIMENT = "ab_spj_test_exp"  # the kw.txt's EXPERIMENT of the plates with a start time
FILE_SIZE = 600_000  # bytes per plane file, as the kw.txt's __IMAGEFILESIZE counts them (not the files' own size)
# one measurement each: GUID, PLATENAME, {well: number of fields}, timepoints, whether planes are in well folders, and
# the index's PlateRows x PlateColumns and MeasurementStartTime (None: not in the index)
PLATES = [
    ("3f2a8c1e-0d4b-4c7a-9e21-6b5d8f0a1c11", "Plate A", {"r01c01": 2, "r01c02": 2, "r02c01": 1, "r02c02": 1}, 1, False,
     (8, 12), "2026-12-01T10:00:00"),
    ("8b7e6d5c-4a3b-4291-8f0e-1d2c3b4a5f22", "Plate B", {"r02c03": 3}, 1, True, (16, 24), "2026-12-02T11:30:00"),
    ("c4d3e2f1-a0b9-4c8d-8e7f-6a5b4c3d2e33", "Time", {"r03c01": 1}, 2, False, None, None),
]
MISSING_PLANE = ("Plate B", "r02c03", 2, 3, 2)  # (plate, well, field, plane, channel) deleted after writing
FLATFIELD = ("{Background: {Character: NonFlat, Mean: 100.0, NormalizationMean: 1.0, Profile: {Coefficients: "
             "[[1.0], [0.05, -0.04], [-0.1, 0.02, -0.08]], Dims: [512, 512], Origin: [255.5, 255.5], Scale: "
             "[0.001953125, 0.001953125], Type: Polynomial}}, Channel: CHANNEL_ID, ChannelName: CHANNEL_NAME, "
             "Foreground: {Character: Flat, Profile: {Type: Identity}}, Version: Acapella:2013}")  # a profile's text


def field_stack(plate_index, well_index, field, timepoint):  # (2, z, y, x) uint16 planes of a field (same each call)
    return make_image(1000 * plate_index + 100 * well_index + 10 * field + timepoint, SHAPE, N_NUCLEI)


def measurement_folder(archive, plate, layout="5.x"):  # a PLATES entry's measurement folder in an archive of layout
    guid, name, *_, measured = plate
    if layout == "5.x":
        return os.path.join(archive, "hs", guid)
    start = measured.replace(":", "_") if measured else START_53
    return os.path.join(archive, f"{name}__{start}-Measurement 1")


def make_harmony_archive(root, layout="5.x"):  # writes root/archive -> (archive, {(GUID, well, field, t): stack})
    import tifffile
    new = layout == "5.3"
    archive = os.path.join(root, "archive")
    stacks = {}
    for p, (guid, name, wells, n_times, in_folders, size, measured) in enumerate(PLATES):
        measurement = measurement_folder(archive, PLATES[p], layout)
        images_dir = os.path.join(measurement, "Images" if new else "images")
        os.makedirs(images_dir)
        entries, maps = [], []
        for c, channel in CHANNELS.items():
            maps.append(f'<Entry ChannelID="{c}"><ChannelName>{channel}</ChannelName>'
                        f'<ImageResolutionX Unit="m">{PIXEL_M}</ImageResolutionX>'
                        f'<ImageResolutionY Unit="m">{PIXEL_M}</ImageResolutionY>'
                        + ('<ObjectiveMagnification Unit="">63</ObjectiveMagnification>' if new else "") + '</Entry>')
        n_files = 0
        for w, (well, n_fields) in enumerate(wells.items()):
            row, col = int(well[1:3]), int(well[4:6])
            folder = os.path.join(images_dir, f"{row:02d}{col:02d}") if in_folders else images_dir
            os.makedirs(folder, exist_ok=True)
            for f in range(1, n_fields + 1):
                for t in range(1, n_times + 1):
                    stack = field_stack(p, w, f, t)
                    stacks[(guid, well, f, t)] = stack
                    for c in CHANNELS:
                        for z in range(1, SHAPE[0] + 1):
                            file = f"r{row:02d}c{col:02d}f{f:02d}p{z:02d}-ch{c}sk{t}fk1fl1.tiff"
                            # LZW, as Harmony writes its planes: reading them needs imagecodecs
                            tifffile.imwrite(os.path.join(folder, file), stack[c - 1, z - 1], compression="lzw")
                            n_files += 1
                            url = f"{row:02d}{col:02d}/{file}" if in_folders else file
                            offset = 60.0 * (t - 1) + 0.5 * (c - 1) + 0.1 * (z - 1)
                            entries.append(
                                f"<Image Version=\"1\"><id>{row:02d}{col:02d}K{t}F{f}P{z}R{c}</id><State>Ok</State>"
                                f"<URL>{url}</URL><Row>{row}</Row><Col>{col}</Col><FieldID>{f}</FieldID>"
                                f"<PlaneID>{z}</PlaneID><TimepointID>{t}</TimepointID><ChannelID>{c}</ChannelID>"
                                f"<PositionZ Unit=\"m\">{(z - 1) * Z_STEP_M - 3e-6:.9f}</PositionZ>"
                                f"<MeasurementTimeOffset Unit=\"s\">{offset:.2f}</MeasurementTimeOffset></Image>")
        plate_xml = ((f"<MeasurementID>{guid}</MeasurementID>" if new else "")
                     + (f"<PlateRows>{size[0]}</PlateRows><PlateColumns>{size[1]}</PlateColumns>" if size else "")
                     + (f"<MeasurementStartTime>{measured}</MeasurementStartTime>" if measured else ""))
        wells_xml = "".join(f"<Well><id>{w}</id><Image id=\"x\"/></Well>" for w in wells)  # <Image> with no URL
        namespace = NAMESPACE_53 if new else NAMESPACE
        index = (f'<?xml version="1.0" encoding="utf-8"?><EvaluationInputData xmlns="{namespace}" Version="2">'
                 f'<Plates><Plate><PlateID>{name}</PlateID><Name>{name}</Name>{plate_xml}</Plate></Plates>'
                 f'<Wells>{wells_xml}</Wells>'
                 f'<Maps><Map>{"".join(maps)}</Map></Maps><Images>{"".join(entries)}</Images></EvaluationInputData>')
        with open(os.path.join(images_dir, "Index.xml"), "w", encoding="utf-8") as file:
            file.write(index)
        keywords = {"OBJECTTYPE": "MEASUREMENT", "PLATENAME": name, "MEASWELLS": len(wells),
                    "FIELDS": max(wells.values()), "PLANES": SHAPE[0], "TIMEPOINTS": n_times,
                    "CHANNEL": list(CHANNELS.values()), "__NROFIMAGEFILES": n_files}
        if measured:  # as Harmony writes them; the third plate has none (an older version, or a copy)
            keywords.update({"EXPERIMENT": EXPERIMENT, "MAGNIFICATION": "63", "__IMAGEFILESIZE": n_files * FILE_SIZE})
        kw_name = "-".join(guid.split("-")[:-1]) + ".kw.txt"
        if not new:  # 5.3 has no kw.txt
            with open(os.path.join(measurement, kw_name), "w", encoding="utf-8") as file:
                file.write("Version 1.0\n" + json.dumps(keywords) + "\nTimestamp: 2026-12-01\nChecksum: 0\n")
        flatfield_dir = os.path.join(measurement, "FFC_Profile" if new else "flatfieldcorrection")
        os.makedirs(flatfield_dir)
        profiles = "".join(f'<Entry ChannelID="{c}"><FlatfieldProfile>'
                           f'{FLATFIELD.replace("CHANNEL_ID", str(c)).replace("CHANNEL_NAME", n)}'
                           f'</FlatfieldProfile></Entry>' for c, n in reversed(CHANNELS.items()))  # not in ID order
        if new:  # (its index has no profiles here, so they can only come from FFC_Profile)
            with open(os.path.join(flatfield_dir, "FFC_Profile_Measurement 1.xml"), "w", encoding="utf-8") as file:
                file.write(f'<?xml version="1.0"?><Results xmlns="{NAMESPACE_53}"><Map>{profiles}</Map></Results>')
            os.makedirs(os.path.join(measurement, "Assaylayout"))
            with open(os.path.join(measurement, "Assaylayout", "Unnamed.xml"), "w", encoding="utf-8") as file:
                file.write(f'<?xml version="1.0"?><AssayLayout xmlns="{NAMESPACE_53}"/>')
        else:
            with open(os.path.join(flatfield_dir, "flatfield.xml"), "w", encoding="utf-8") as file:
                file.write(f'<?xml version="1.0"?><FlatfieldCorrection xmlns="{NAMESPACE}"><Map>{profiles}</Map>'
                           f'</FlatfieldCorrection>')
    plate, well, f, z, c = MISSING_PLANE
    measurement = measurement_folder(archive, next(entry for entry in PLATES if entry[1] == plate), layout)
    row, col = int(well[1:3]), int(well[4:6])
    os.remove(os.path.join(measurement, "Images" if new else "images", f"{row:02d}{col:02d}",
                           f"r{row:02d}c{col:02d}f{f:02d}p{z:02d}-ch{c}sk1fk1fl1.tiff"))
    return archive, stacks


def copy_metadata(archive, dest):  # each measurement's kw.txt and Index.xml (no planes) -> {GUID: Index.xml path}
    indexes = {}
    for guid, *_ in PLATES:
        source, target = os.path.join(archive, "hs", guid), os.path.join(dest, "hs", guid)
        os.makedirs(os.path.join(target, "images"))
        kw = next(name for name in os.listdir(source) if name.endswith(".kw.txt"))
        shutil.copyfile(os.path.join(source, kw), os.path.join(target, kw))
        indexes[guid] = os.path.join(target, "images", "Index.xml")
        shutil.copyfile(os.path.join(source, "images", "Index.xml"), indexes[guid])
    return indexes
