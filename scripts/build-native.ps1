# Gets the C and C++ libraries that bookspotter needs into ~\.cache\bookspotter-build, and tells
# cargo where they are. Needs Rust, git and Visual Studio's C++ build tools (2019 or later). What is
# already there is left alone, so it is safe to run again. The Windows twin of build-native.sh.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$here = Split-Path -Parent $PSScriptRoot
$base = if ($env:BOOKSPOTTER_BUILD) { $env:BOOKSPOTTER_BUILD } else { Join-Path $env:USERPROFILE '.cache\bookspotter-build' }
$opencv = '4.14.0'
$opencvSum = '5f266a8b73bed535962d7e861a6457e32a0dd5f463ad0a7cf8707a135469be63'
$ort = '1.24.4'  # the build that can use the graphics card
$ortSum = '6633b2bf8f79be17d55e84c9a76bad4729fc8abd53148bc28f407d24ff106460574b4a05c7e958ed9099a927675528505fa12dc588b64f754eb585dc9814d5e0'
$llvm = '23.1.7'
$llvmSum = 'cd0b22824b56c238f1049d87d62e849469b1cc8e8101b594e1d96d66d12ddbac'
$vcpkg = '2026.10.16'
$triplet = 'x64-windows-static-md'
New-Item -ItemType Directory -Force $base | Out-Null

# Download a file and check its SHA-256 or SHA-512 sum
function Get-Checked($url, $sum) {
    $file = Join-Path $base (Split-Path -Leaf $url)
    if (-not (Test-Path $file)) {
        & curl.exe -fsSL --retry 5 -o "$file.part" $url
        if ($LASTEXITCODE -ne 0) { throw "Could not download $url" }
        Move-Item "$file.part" $file
    }
    $kind = if ($sum.Length -eq 128) { 'SHA512' } else { 'SHA256' }
    if ((Get-FileHash $file -Algorithm $kind).Hash -ne $sum) {
        Remove-Item $file
        throw "$url failed its checksum; not using it"
    }
    $file
}
function Assert-Ok($what) { if ($LASTEXITCODE -ne 0) { throw "$what failed" } }

$cv = Join-Path $base "opencv-$opencv"
if (-not (Test-Path "$cv\opencv\build\include")) {
    Write-Host "Getting OpenCV $opencv (203 MB)"
    $file = Get-Checked "https://github.com/opencv/opencv/releases/download/$opencv/opencv-$opencv-windows.exe" $opencvSum
    Start-Process $file -ArgumentList "-o`"$cv`"", '-y' -Wait  # it unpacks itself
    Remove-Item $file
}
$cvLibs = Get-ChildItem "$cv\opencv\build\x64" -Directory -Filter 'vc*' | Sort-Object Name | Select-Object -First 1
$world = Get-ChildItem "$($cvLibs.FullName)\lib" -Filter 'opencv_world*.lib' | Where-Object BaseName -NotMatch 'd$'
if (-not $world) { throw "OpenCV was not unpacked properly; delete $cv and try again" }

$ortHome = Join-Path $base "onnxruntime-directml-$ort"
$ortLibs = Join-Path $ortHome 'runtimes\win-x64\native'
if (-not (Test-Path "$ortLibs\onnxruntime.dll")) {
    Write-Host "Getting ONNX Runtime $ort with DirectML (12 MB)"
    $name = 'microsoft.ml.onnxruntime.directml'
    $file = Get-Checked "https://api.nuget.org/v3-flatcontainer/$name/$ort/$name.$ort.nupkg" $ortSum
    Move-Item $file "$file.zip" -Force  # Expand-Archive goes by the name
    Expand-Archive "$file.zip" $ortHome -Force
    Remove-Item "$file.zip"
}

$llvmHome = Join-Path $base "llvm-$llvm"
$libclang = Get-ChildItem $llvmHome -Recurse -Filter libclang.dll -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $libclang) {  # reads OpenCV's headers for its Rust bindings
    Write-Host "Getting LLVM $llvm (640 MB)"
    $file = Get-Checked "https://github.com/llvm/llvm-project/releases/download/llvmorg-$llvm/LLVM-$llvm-win64.msi" $llvmSum
    # /a only unpacks it: nothing is installed, and it needs no administrator
    $unpack = Start-Process msiexec.exe -ArgumentList '/a', "`"$file`"", '/qn', "TARGETDIR=`"$llvmHome`"" -Wait -PassThru
    if ($unpack.ExitCode -ne 0) { throw "Unpacking LLVM failed ($($unpack.ExitCode))" }
    Remove-Item $file
    $libclang = Get-ChildItem $llvmHome -Recurse -Filter libclang.dll | Select-Object -First 1
}

$vcpkgHome = Join-Path $base 'vcpkg'
if (-not (Test-Path "$vcpkgHome\installed\$triplet\lib\heif.lib")) {  # for iPhone photos
    Write-Host 'Building libheif and libde265 (several minutes)'
    if (-not (Test-Path "$vcpkgHome\.git")) {
        & git clone -q --depth 1 --branch $vcpkg -c advice.detachedHead=false https://github.com/microsoft/vcpkg.git $vcpkgHome
        Assert-Ok 'Fetching vcpkg'
    }
    if (-not (Test-Path "$vcpkgHome\vcpkg.exe")) {
        & "$vcpkgHome\bootstrap-vcpkg.bat" -disableMetrics | Out-Host
        Assert-Ok 'Setting up vcpkg'
    }
    & "$vcpkgHome\vcpkg.exe" install "libheif[core]:$triplet" --vcpkg-root $vcpkgHome --disable-metrics --clean-after-build | Out-Host
    Assert-Ok 'Building libheif'
}

# Windows looks for DLLs beside the program first. An older onnxruntime.dll comes with Windows itself,
# so a folder in PATH would not do. What cargo starts gets them from run-with-dlls.cmd.
$dlls = @(Get-ChildItem "$($cvLibs.FullName)\bin" | Where-Object Name -Match "^($($world.BaseName)|opencv_videoio_.*(?<!d))\.dll$") +
        @(Get-ChildItem $ortLibs -Filter 'onnxruntime*.dll')
foreach ($place in 'dlls', 'release', 'debug') {
    New-Item -ItemType Directory -Force "$here\target\$place" | Out-Null
    $dlls | Copy-Item -Destination "$here\target\$place" -Force
}

function Get-Slashed($path) { $path -replace '\\', '/' }
New-Item -ItemType Directory -Force "$here\.cargo" | Out-Null
$config = @"
# Written by scripts/build-native.ps1 for this computer; not kept in git.
[env]
OPENCV_LINK_PATHS = "$(Get-Slashed "$($cvLibs.FullName)\lib")"
OPENCV_INCLUDE_PATHS = "$(Get-Slashed "$cv\opencv\build\include")"
OPENCV_LINK_LIBS = "$($world.BaseName)"
ORT_LIB_PATH = "$(Get-Slashed $ortLibs)"
ORT_PREFER_DYNAMIC_LINK = "1"
LIBCLANG_PATH = "$(Get-Slashed $libclang.DirectoryName)"
CLANG_PATH = "$(Get-Slashed $libclang.DirectoryName)/clang.exe"
VCPKG_ROOT = "$(Get-Slashed $vcpkgHome)"
VCPKGRS_TRIPLET = "$triplet"

[target.x86_64-pc-windows-msvc]
runner = "$(Get-Slashed "$here\scripts\run-with-dlls.cmd")"
"@
[IO.File]::WriteAllText("$here\.cargo\config.toml", $config + "`n")  # without a byte order mark
Write-Host 'Ready: cargo build --release'
