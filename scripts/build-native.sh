#!/bin/zsh
# Builds the C and C++ libraries that bookspotter needs into ~/.cache/bookspotter-build, and
# tells cargo where they are. Needs Rust, Homebrew (only to fetch sources) and Apple's command
# line tools. What is already built is left alone, so it is safe to run again.
set -euo pipefail

here=${0:A:h:h}
base=${BOOKSPOTTER_BUILD:-$HOME/.cache/bookspotter-build}
prefix=$base/prefix
opencv=4.14.0
ort=1.32.0
ort_sum=8ddca23f532b9d4fbb279ba9b08dab6c0ac94fdc9aec2eb44a1db7049216c043
jobs=${JOBS:-5}
mkdir -p $base/src $prefix/lib/pkgconfig
export PATH=$prefix/bin:$PATH PKG_CONFIG_PATH=$prefix/lib/pkgconfig HOMEBREW_NO_AUTO_UPDATE=1

# source NAME: fetch and unpack a package's source, and go to it
source_of() {
  local name=${1%@*}
  local found=($base/src/$name{,@*}-*(N/))
  (( $#found )) || brew unpack --destdir=$base/src $1 >&2
  found=($base/src/$name{,@*}-*(N/))
  cd $found[-1]
}
quietly() { "$@" > $base/build.log 2>&1 || { tail -30 $base/build.log; exit 1; } }

if [[ ! -x $prefix/bin/pkg-config ]]; then
  echo "Building pkgconf"; source_of pkgconf
  quietly ./configure --prefix=$prefix --disable-shared --with-pkg-config-dir=$prefix/lib/pkgconfig
  quietly make -j$jobs install; ln -sf pkgconf $prefix/bin/pkg-config
fi
if ! command -v cmake > /dev/null; then
  echo "Building cmake (several minutes)"; source_of cmake
  quietly ./bootstrap --prefix=$prefix --parallel=$jobs -- -DCMAKE_USE_OPENSSL=OFF -DBUILD_TESTING=OFF -DBUILD_CursesDialog=OFF
  quietly make -j$jobs install
fi
if [[ ! -e $prefix/lib/libavformat.dylib ]]; then  # for network streams
  echo "Building ffmpeg"; source_of ffmpeg@7  # OpenCV 4.14 does not build with 9
  quietly ./configure --prefix=$prefix --enable-shared --disable-static --disable-programs --disable-doc \
    --disable-autodetect --enable-videotoolbox --enable-securetransport --enable-zlib --disable-encoders \
    --disable-muxers --install-name-dir=$prefix/lib
  quietly make -j$jobs install
fi
common=(-DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$prefix -DCMAKE_PREFIX_PATH=$prefix
        -DCMAKE_INSTALL_NAME_DIR=$prefix/lib -DBUILD_SHARED_LIBS=ON -DCMAKE_POLICY_VERSION_MINIMUM=3.5)
if [[ ! -e $prefix/lib/libheif.dylib ]]; then  # for iPhone photos
  echo "Building libde265 and libheif"; source_of libde265
  quietly cmake -S . -B build $common -DENABLE_SDL=OFF -DENABLE_DECODER=OFF -DENABLE_ENCODER=OFF
  quietly cmake --build build -j$jobs --target install; source_of libheif
  quietly cmake -S . -B build $common -DWITH_EXAMPLES=OFF -DWITH_GDK_PIXBUF=OFF -DBUILD_TESTING=OFF \
    -DENABLE_PLUGIN_LOADING=OFF -DWITH_LIBDE265=ON -DWITH_X265=OFF -DWITH_AOM_DECODER=OFF -DWITH_AOM_ENCODER=OFF \
    -DWITH_LIBSHARPYUV=OFF -DBUILD_DOCUMENTATION=OFF
  quietly cmake --build build -j$jobs --target install
fi
if [[ ! -e $prefix/lib/libopencv_objdetect.dylib ]]; then
  echo "Building OpenCV $opencv (several minutes)"
  [[ -d $base/opencv-src ]] ||
    git clone -q --depth 1 --branch $opencv https://github.com/opencv/opencv.git $base/opencv-src
  quietly cmake -S $base/opencv-src -B $base/opencv-build $common -DOPENCV_GENERATE_PKGCONFIG=ON \
    -DBUILD_LIST=core,imgproc,imgcodecs,videoio,highgui,calib3d,features2d,objdetect -DBUILD_TESTS=OFF \
    -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_opencv_apps=OFF -DBUILD_JAVA=OFF -DBUILD_JPEG=ON -DBUILD_PNG=ON \
    -DBUILD_TIFF=ON -DBUILD_WEBP=ON -DBUILD_ZLIB=ON -DWITH_FFMPEG=ON -DWITH_AVFOUNDATION=ON -DWITH_OPENEXR=OFF \
    -DWITH_OPENJPEG=OFF -DWITH_JASPER=OFF -DWITH_AVIF=OFF -DWITH_EIGEN=OFF -DWITH_OPENCL=OFF -DWITH_ITT=OFF \
    -DWITH_PROTOBUF=OFF -DWITH_QUIRC=OFF -DWITH_OBSENSOR=OFF -DWITH_ADE=OFF
  quietly cmake --build $base/opencv-build -j$jobs --target install
fi
if [[ ! -e $prefix/lib/libonnxruntime.dylib ]]; then
  echo "Installing ONNX Runtime $ort"; mkdir -p $base/ort; cd $base/ort
  name=onnxruntime-osx-arm64-$ort
  [[ -e $name.tgz ]] || curl -fsSLO https://github.com/microsoft/onnxruntime/releases/download/v$ort/$name.tgz
  echo "$ort_sum  $name.tgz" | shasum -a 256 -c - > /dev/null
  tar xzf $name.tgz
  cp -R $name/lib/libonnxruntime*.dylib $prefix/lib/
fi

mkdir -p $here/.cargo
cat > $here/.cargo/config.toml <<END
# Written by scripts/build-native.sh for this computer; not kept in git.
[env]
PKG_CONFIG_PATH = "$prefix/lib/pkgconfig"
PKG_CONFIG = "$prefix/bin/pkg-config"
OPENCV_LINK_PATHS = "$prefix/lib"
OPENCV_INCLUDE_PATHS = "$prefix/include/opencv4"
OPENCV_LINK_LIBS = "opencv_highgui,opencv_objdetect,opencv_calib3d,opencv_features2d,opencv_videoio,opencv_imgcodecs,opencv_imgproc,opencv_core"
ORT_LIB_PATH = "$prefix/lib"
ORT_PREFER_DYNAMIC_LINK = "1"
LIBCLANG_PATH = "$(xcode-select -p)/usr/lib"
DYLD_FALLBACK_LIBRARY_PATH = "$(xcode-select -p)/usr/lib"

[target.aarch64-apple-darwin]
rustflags = ["-C", "link-arg=-Wl,-rpath,$prefix/lib"]
END
echo "Ready: cargo build --release"
