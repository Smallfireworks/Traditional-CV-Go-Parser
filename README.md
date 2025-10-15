# Go Board Image to SGF Converter (C++ Traditional CV Approach)

## About The Project

This project is a C++ command-line application designed to analyze an image of a 19x19 Go board and convert the detected stone positions into a Smart Game Format (SGF) file.

The primary goal of this project was to explore the capabilities and challenges of using **traditional computer vision techniques** with the OpenCV library for this task. It serves as an educational tool to practice C++ and understand the entire pipeline from image processing to data extraction.

This repository represents the journey of building such a tool, including the various challenges encountered and the evolution of the algorithm.

### Core Features

- **Board Boundary Detection**: Uses Hough Line Transform on the entire image to robustly find the four outermost edges of the board, even when stones are placed on the first or nineteenth lines.
- **Perspective Correction**: Calculates the four corner points from the boundary lines and applies a perspective transform to get a perfect, top-down view of the board.
- **Grid Inference**: Mathematically calculates the positions of all 361 intersections based on the corrected top-down view, avoiding the instability of detecting internal grid lines.
- **Stone Recognition**: Converts the board image to the HSV color space and uses data-driven thresholds to identify black stones (by low brightness) and white stones (by low saturation).
- **SGF Generation**: Outputs the final board state as a standard `.sgf` file, ready to be used in any Go software.
- **Professional Visualization**: Displays the final result with standard Go coordinates (A-T, 1-19) for easy verification.

## Getting Started

### Prerequisites

- A C++17 compliant compiler (e.g., MSVC, GCC, Clang)
- CMake (version 3.10 or higher)
- OpenCV (version 4.x recommended) - Pre-built libraries for your compiler are the easiest way to start.

### Building the Project

1.  **Clone the repository:**
    ```sh
    git clone [your-repo-url]
    ```
2.  **Configure `CMakeLists.txt`:**
    Open the `CMakeLists.txt` file and update the `OpenCV_DIR` variable to point to the `build` directory of your OpenCV installation.
    ```cmake
    # Example for Windows
    set(OpenCV_DIR "C:/dev/opencv/build")
    ```
3.  **Build with CMake (VS Code example):**
    - Open the project folder in Visual Studio Code with the CMake Tools extension installed.
    - Select a compatible compiler kit (e.g., Visual Studio Build Tools).
    - Run the "CMake: Configure" command.
    - Run the "CMake: Build" command.
4.  **Handle DLLs (Windows):**
    Copy the necessary OpenCV DLL files (e.g., `opencv_world4xx.dll`) from your OpenCV `bin` directory to the `build/Debug` directory where the final executable is located.

## Usage

1.  **Update Image Path:**
    In `main.cpp`, change the `image_path` variable to the full path of the board image you want to process.
    ```cpp
    std::string image_path = "C:/path/to/your/go_board.png";
    ```
2.  **Run the Executable:**
    Execute the compiled program (e.g., `Go_img2sgfApp.exe`) from the `build/Debug` directory.
3.  **Check the Output:**
    - A window titled "Final Professional Result" will display the visual result of the recognition.
    - An `output.sgf` file will be created in the same directory as the executable.

## Limitations and Known Issues

This project, relying solely on traditional CV, has several inherent limitations that were discovered during development:

1.  **High Sensitivity to Image Quality**: The initial boundary detection is highly dependent on the quality of the Canny edge detection. Images that are blurry, have low contrast between the board and the background, or contain complex textures near the board edges may cause the initial Hough Transform to fail.

2.  **Vulnerability to Lighting and Reflections**: The stone recognition logic uses fixed HSV thresholds. While more robust than simple grayscale, it can still be fooled by:

    - Strong overhead lighting causing bright glare on black stones.
    - Shadows making the board background appear as dark as a black stone.
    - Unusual stone materials (e.g., matte white stones, glossy black stones) that alter HSV properties.

3.  **No Support for Markings**: The algorithm cannot handle images with analysis markings, move numbers, or other non-stone elements on the board. These will likely be misidentified or interfere with the line detection.

4.  **Failure on Unconventional Boards**: The program assumes a standard wood-colored board. A board with a very dark or very light color (e.g., a glass or slate board) would require significant recalibration of the HSV thresholds.

### Conclusion of this Approach

This project successfully demonstrates the power of a well-structured traditional computer vision pipeline. However, its limitations highlight why modern, production-grade systems for this task often rely on **Deep Learning (CNN) models**. A CNN can learn to be invariant to lighting, stone texture, and background noise in a way that is extremely difficult to achieve with hand-tuned algorithms.

This repository serves as a testament to the traditional approach and provides a solid foundation for understanding why a CNN-based solution is the necessary next step for achieving true robustness.
