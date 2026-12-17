# pip install

{% include [supported-versions](../_includes/work_src/reusage-installation/python__supported-versions.md) %}

To install {{ product }} from pip:

1. Run the following command:

    ```no-highlight
    pip install catboost
    ```

    {% note info %}

    [PyPI](https://pypi.org/) contains precompiled wheels for most commonly used platform configurations:

    |Operating system|CPU architectures|GPU support using [CUDA](https://developer.nvidia.com/cuda-zone)|
    |--------|-----------------|------------|
    | macOS (versions currently supported by Apple) | x86_64 and arm64 |no|
    | Linux (compatible with [manylinux2014 platform tag](https://peps.python.org/pep-0599/) ) | x86_64 and aarch64 |yes|
    | Windows 10 and 11 | x86_64 |yes|

    If the platform where the installation is performed is incompatible with platform tags of the available precompiled wheels then `pip` will try to build {{ product }} python package from source. This approach requires certain [build dependencies and requirements](python-installation-method-build-from-source.md#dependencies-and-requirements) to be set up before the installation.

    {% endnote %}

    {% note info %}

    Release native binaries for x86_64 CPU architectures are built with SIMD extensions SSE2, SSE3, SSSE3, SSE4 enabled. If you need to run {{ product }} on older CPUs that do not support these instruction sets [build {{ product }} package from source](../installation/python-installation-method-build-from-source.md)

    {% endnote %}

    {% note info %}

    Wheels with GPU support for AMD GPUs using [ROCm](https://www.amd.com/en/products/software/rocm.html) (Linux x86_64 and Windows x86_64, Python 3.10 to 3.14) are published on the [{{ product }} ROCm releases page](https://github.com/AMD-Ecosystem/catboost/releases). The version of each wheel names the ROCm release it is built for and the revision of the AMD GPU build (for example `1.2.10+rocm10.2.amd0` for the first build for ROCm 10.2; a fixed build of the same version is `.amd1`). Download the wheel that matches your Python version and platform and install it together with the ROCm runtime packages it requires:

    ```no-highlight
    pip install catboost-<version>+rocm<ROCm version>.amd<revision>-<python tag>-<platform tag>.whl --extra-index-url https://stable.repo.amd.com/rocm/whl-next/
    ```

    User-defined objectives and metrics for GPU training written with `numba.cuda` are not available with these wheels: `numba` compiles them for NVIDIA GPUs only.

    On AMD APUs (processors with an integrated GPU, such as the Radeon 8060S), the GPU memory that HIP reports includes shared system memory, so the default reservation of 95% of it can exceed what the system can back. Lower it with the `gpu_ram_part` parameter, for example to a value from 0.1 to 0.3.

    {% endnote %}

1. Install visualization tools:
    1. {% include [visualization-tools-install-apywidgets-short](../_includes/work_src/reusage-installation/install-apywidgets-short.md) %}

    ```no-highlight
    pip install ipywidgets
    ```

    1. {% include [visualization-tools-turn-on-the-widgets-extension-intro](../_includes/work_src/reusage-installation/turn-on-the-widgets-extension-intro.md) %}

    ```no-highlight
    jupyter nbextension enable --py widgetsnbextension
    ```

    Refer to the following sections for details:
    - [Data visualization](../features/visualization.md)
    - [Additional packages for data visualization support](../installation/python-installation-additional-data-visualization-packages.md)

1. User-defined functions:

    {% include [python__user-defined-function-dependencies](../_includes/work_src/reusage-installation/python__user-defined-functions-dependencies.md) %}
