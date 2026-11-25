from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
root=Path(__file__).resolve().parents[1]
extras=['REPORT.md','FINAL_AUDIT.md','SOTA_COMPARISON.md','WIN_LOSS_MATRIX.md','tables/extended_owen_comparison.csv','tables/paired.csv','tables/coverage.csv','tables/baseline_serving.csv']
with ZipFile(root/'class_presentation.zip','w',compression=ZIP_DEFLATED) as out:
    for folder in ['report','slides','figures']:
        for p in sorted((root/folder).glob('*')):
            if p.is_file():out.write(p,p.relative_to(root))
    for p in sorted((root/'tables').glob('*.tex')):out.write(p,p.relative_to(root))
    for name in extras:out.write(root/name,name)
