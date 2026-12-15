import os
import pydicom


def group_by_series(image_dir: str) -> None:
    for root, _, files in os.walk(image_dir):
        if files and files[0].endswith('.dcm'):
            series_desc = pydicom.dcmread(
                os.path.join(root, files[0]),
                specific_tags=['SeriesDescription']
            ).SeriesDescription
            renamed = new_name = os.path.join(
                os.path.dirname(root),
                series_desc.replace(' ', '_'),
            )
            i = 0
            while os.path.exists(new_name) and new_name != root:
                i += 1
                new_name = f'{renamed} ({i})'
            os.rename(root, new_name)


def find_images_with_annos(image_dir: str, anno_dir: str) -> None:
    for root, _, files in os.walk(image_dir):
        if files and files[0].endswith('.dcm'):
            for file in files:
                ds = pydicom.dcmread(
                    os.path.join(root, file),
                    stop_before_pixels=True
                )
                anno = os.path.join(
                    anno_dir,
                    str(ds.StudyInstanceUID),
                    f'{ds.SOPInstanceUID}.json'
                )
                if os.path.exists(anno):
                    print(ds.PatientName, os.path.basename(root))