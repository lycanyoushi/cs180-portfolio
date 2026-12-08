"""Build, export, validate, and optionally publish the exact current report."""
import argparse
import shutil
from pathlib import Path
import build_report
import export_pdf
import verify_project
import deploy_site
ROOT=Path(__file__).resolve().parent


def finish(publish=False):
    status=build_report.build()
    path=export_pdf.export()
    shutil.copy2(path,ROOT/'web/downloads/Project3-report.pdf')
    verify_project.verify()
    # Include verification in the private submission archive only.
    build_report.package_code(ROOT/'artifacts/project3-code.zip')
    if publish:deploy_site.publish(True)
    return status


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--publish',action='store_true');finish(p.parse_args().publish)
