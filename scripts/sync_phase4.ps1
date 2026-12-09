# Helper script to upload Phase 4 files from Windows to PARAM Rudra
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$ParentDir = Split-Path -Parent $ProjectRoot

Push-Location $ParentDir
try {
    scp -r -P 4422 `
        MBA_BTP_PROJECT\retrace_mamr `
        MBA_BTP_PROJECT\configs `
        MBA_BTP_PROJECT\tests `
        MBA_BTP_PROJECT\phase4.py `
        MBA_BTP_PROJECT\phase5.py `
        MBA_BTP_PROJECT\phase6.py `
        MBA_BTP_PROJECT\phase7.py `
        MBA_BTP_PROJECT\phase8.py `
        MBA_BTP_PROJECT\phase9.py `
        MBA_BTP_PROJECT\slurm `
        navinp_iitp@paramrudra.iitp.ac.in:~/MBA_BTP_PROJECT/
}
finally {
    Pop-Location
}
