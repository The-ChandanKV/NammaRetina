"""Private scan ingestion and portable DICOM Secondary Capture export."""
from datetime import datetime
import io
from pathlib import Path

from PIL import Image, ImageOps


def save_scan(stream, destination):
    # Do not store the original filename, comments, EXIF, GPS or extra frames.
    with Image.open(stream, formats=("JPEG", "PNG", "BMP", "TIFF")) as source:
        if source.width * source.height > 20_000_000 or max(source.size) > 10000:
            raise ValueError("Oversized image")
        if getattr(source, "n_frames", 1) != 1:
            raise ValueError("Expected a single image")
        ImageOps.exif_transpose(source, in_place=True)
        rgb = source if source.mode == "RGB" else source.convert("RGB")
        rgb.info.clear()
        rgb.save(destination, format="PNG", compress_level=2)


def secondary_capture(path, patient, report):
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    ds = FileDataset(None, {}, file_meta=meta, preamble=bytes(128))
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.SpecificCharacterSet = "ISO_IR 192"
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.PatientID = f"NR-{patient['patient_id']}"
    ds.PatientName = ""
    ds.PatientBirthDate = ""
    ds.PatientSex = ""
    ds.StudyDate = ds.StudyTime = ds.AccessionNumber = ds.ReferringPhysicianName = ""
    ds.StudyID = str(report["report_id"])[:16]
    ds.SeriesNumber = ds.InstanceNumber = 1
    ds.Modality = "OT"
    ds.ConversionType = "WSD"
    ds.Manufacturer = ds.SecondaryCaptureDeviceManufacturer = "NammaRetina"
    ds.ImageType = ["DERIVED", "SECONDARY"]
    ds.SeriesDescription = "Fundus photograph - secondary capture"
    ds.PatientOrientation = ""
    if report.get("eye") in ("Left", "Right"):
        ds.Laterality = report["eye"][0]
    now = datetime.now()
    ds.ContentDate, ds.ContentTime = now.strftime("%Y%m%d"), now.strftime("%H%M%S")
    with Image.open(Path(path)) as source:
        ImageOps.exif_transpose(source, in_place=True)
        rgb = source if source.mode == "RGB" else source.convert("RGB")
        ds.Columns, ds.Rows = rgb.size
        ds.SamplesPerPixel = 3
        ds.PhotometricInterpretation = "RGB"
        ds.PlanarConfiguration = 0
        ds.BitsAllocated = ds.BitsStored = 8
        ds.HighBit = 7
        ds.PixelRepresentation = 0
        ds.PixelData = rgb.tobytes()
    output = io.BytesIO()
    ds.save_as(output, enforce_file_format=True)
    output.seek(0)
    return output

