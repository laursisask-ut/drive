#!/bin/bash

# Usage: ./build_env.sh pong [local|fast|web]

ENV=$1
MODE=${2:-local}
PLATFORM="$(uname -s)"

if [ "$ENV" = "visualize" ] || [ "$ENV" = "evaluate" ] || [ "$ENV" = "debug_straight" ]; then
    SRC_DIR="pufferlib/ocean/drive"
else
    SRC_DIR="pufferlib/ocean/$ENV"
fi
WEB_OUTPUT_DIR="build_web/$ENV"
RAYLIB_NAME='raylib-5.5_macos'
BOX2D_NAME='box2d-macos-arm64'
if [ "$PLATFORM" = "Linux" ]; then
    RAYLIB_NAME='raylib-5.5_linux_amd64'
    BOX2D_NAME='box2d-linux-amd64'
fi
if [ "$MODE" = "web" ]; then
    RAYLIB_NAME='raylib-5.5_webassembly'
    BOX2D_NAME='box2d-web'
fi

LINK_ARCHIVES="./$RAYLIB_NAME/lib/libraylib.a"
if [ "$ENV" = "impulse_wars" ]; then
    LINK_ARCHIVES="$LINK_ARCHIVES ./$BOX2D_NAME/libbox2d.a"
fi

# Create build output directory
mkdir -p "$WEB_OUTPUT_DIR"

if [ "$MODE" = "web" ]; then
    echo "Building $ENV for web deployment..."
    emcc \
        -o "$WEB_OUTPUT_DIR/game.html" \
        "$SRC_DIR/$ENV.c" \
        -O3 \
        -Wall \
        $LINK_ARCHIVES \
        -I./$RAYLIB_NAME/include \
        -I./$BOX2D_NAME/include \
        -I./$BOX2D_NAME/src \
        -I./pufferlib/extensions \
        -I./pufferlib \
        -L. \
        -L./$RAYLIB_NAME/lib \
        -sASSERTIONS=2 \
        -gsource-map \
        -s USE_GLFW=3 \
        -s USE_WEBGL2=1 \
        -s ASYNCIFY \
        -sFILESYSTEM \
        -s FORCE_FILESYSTEM=1 \
        --shell-file ./scripts/minshell.html \
        -sINITIAL_MEMORY=512MB \
        -sALLOW_MEMORY_GROWTH \
        -sSTACK_SIZE=512KB \
        -DNDEBUG \
        -DPLATFORM_WEB \
        -DGRAPHICS_API_OPENGL_ES3 \
        --preload-file pufferlib/resources/$1@resources/$1 \
        --preload-file pufferlib/resources/shared@resources/shared
    echo "Web build completed: $WEB_OUTPUT_DIR/game.html"
    echo "Preloaded files:"
    echo "  pufferlib/resources/$1@resources$1"
    echo "  pufferlib/resources/shared@resources/shared"
    exit 0
fi

# Detect available compiler and set compiler-specific flags
if command -v clang >/dev/null 2>&1; then
    COMPILER="clang"
    CXX_COMPILER="${CXX:-clang++}"
    ERROR_LIMIT_FLAG="-ferror-limit=3"
    echo "Using clang compiler"
else
    COMPILER="gcc"
    CXX_COMPILER="${CXX:-g++}"
    ERROR_LIMIT_FLAG="-fmax-errors=3"
    echo "Using gcc compiler (clang not found)"
fi

FLAGS=(
    -Wall
    -I./$RAYLIB_NAME/include
    -I./$BOX2D_NAME/include
    -I./$BOX2D_NAME/src
    -I./pufferlib/extensions
    -I./inih-r62
    "$SRC_DIR/$ENV.c" -o "$ENV"
    ./inih-r62/ini.c
    $LINK_ARCHIVES
    -lm
    -lpthread
    -llz4
    $ERROR_LIMIT_FLAG
    -DPLATFORM_DESKTOP
)


if [ "$PLATFORM" = "Darwin" ]; then
    FLAGS+=(
        -framework Cocoa
        -framework IOKit
        -framework CoreVideo
    )
fi

if [ "$ENV" = "visualize" ]; then
    PYTHON_BIN="${PUFFER_TORCH_PYTHON:-.venv/bin/python}"
    if [ ! -x "$PYTHON_BIN" ]; then
        PYTHON_BIN="python3"
    fi

    TORCH_LIB_DIR="$("$PYTHON_BIN" - <<'PY'
from torch.utils.cpp_extension import library_paths
print(library_paths()[0])
PY
)"

    TORCH_INCLUDE_FLAGS=()
    while IFS= read -r include_dir; do
        TORCH_INCLUDE_FLAGS+=("-I$include_dir")
    done < <("$PYTHON_BIN" - <<'PY'
from torch.utils.cpp_extension import include_paths
for path in include_paths():
    print(path)
PY
)

    COMMON_C_FLAGS=(
        -Wall
        -I./$RAYLIB_NAME/include
        -I./$BOX2D_NAME/include
        -I./$BOX2D_NAME/src
        -I./pufferlib/extensions
        -I./inih-r62
        -DPLATFORM_DESKTOP
        $ERROR_LIMIT_FLAG
    )

    LINK_FLAGS=(
        $LINK_ARCHIVES
        -lm
        -lpthread
        -llz4
        -L"$TORCH_LIB_DIR"
        -Wl,-rpath,"$TORCH_LIB_DIR"
        -ltorch
        -ltorch_cpu
        -lc10
    )

    if [ "$PLATFORM" = "Darwin" ]; then
        LINK_FLAGS+=(
            -framework Cocoa
            -framework IOKit
            -framework CoreVideo
        )
    fi

    if [ "$MODE" = "local" ]; then
        echo "Building visualize with LibTorch for local testing..."
        OPT_FLAGS=(-g -O0)
        SANITIZER_FLAGS=()
        if [ "$PLATFORM" = "Linux" ]; then
            SANITIZER_FLAGS=(
                -fsanitize=address,undefined,bounds,pointer-overflow,leak
                -fno-omit-frame-pointer
            )
        fi
    elif [ "$MODE" = "fast" ]; then
        echo "Building optimized visualize with LibTorch..."
        OPT_FLAGS=(-pg -O2 -DNDEBUG)
        SANITIZER_FLAGS=()
    else
        echo "Invalid mode specified: local|fast|web"
        exit 1
    fi

    BUILD_DIR="/tmp/puffer_visualize_build_$$"
    mkdir -p "$BUILD_DIR"
    "$COMPILER" "${OPT_FLAGS[@]}" "${COMMON_C_FLAGS[@]}" "${SANITIZER_FLAGS[@]}" \
        -c "$SRC_DIR/$ENV.c" -o "$BUILD_DIR/visualize.o"
    "$COMPILER" "${OPT_FLAGS[@]}" "${COMMON_C_FLAGS[@]}" "${SANITIZER_FLAGS[@]}" \
        -c ./inih-r62/ini.c -o "$BUILD_DIR/ini.o"
    "$CXX_COMPILER" -std=c++17 "${OPT_FLAGS[@]}" "${COMMON_C_FLAGS[@]}" \
        "${TORCH_INCLUDE_FLAGS[@]}" "${SANITIZER_FLAGS[@]}" \
        -c "$SRC_DIR/torch_model.cc" -o "$BUILD_DIR/torch_model.o"
    "$CXX_COMPILER" "${OPT_FLAGS[@]}" "${SANITIZER_FLAGS[@]}" \
        "$BUILD_DIR/visualize.o" "$BUILD_DIR/ini.o" "$BUILD_DIR/torch_model.o" \
        -o "$ENV" "${LINK_FLAGS[@]}"
    rm -rf "$BUILD_DIR"
    echo "Built to: $ENV"
    exit 0
fi

echo ${FLAGS[@]}

if [ "$MODE" = "local" ]; then
    echo "Building $ENV for local testing..."
    if [ "$PLATFORM" = "Linux" ]; then
        # These important debug flags don't work on macos
        FLAGS+=(
            -fsanitize=address,undefined,bounds,pointer-overflow,leak
            -fno-omit-frame-pointer
        )
    fi
    $COMPILER -g -O0 ${FLAGS[@]}
elif [ "$MODE" = "fast" ]; then
    echo "Building optimized $ENV for local testing..."
    $COMPILER -pg -O2 -DNDEBUG ${FLAGS[@]}
    echo "Built to: $ENV"
else
    echo "Invalid mode specified: local|fast|web"
    exit 1
fi
