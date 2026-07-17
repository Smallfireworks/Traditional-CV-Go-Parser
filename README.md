# Go Board Image to SGF Converter (C++ Traditional CV Approach)

## About The Project

This project is a C++ command-line application that analyzes an image of a 19x19 Go board and converts the detected stone positions into a Smart Game Format (SGF) file.

The primary goal of this project was to explore the capabilities and challenges of using **traditional computer vision techniques** with the OpenCV library for this task. It serves as an educational tool to practice C++ and understand the entire pipeline from image processing to data extraction.

This repository represents the journey of building such a tool, including the various challenges encountered and the evolution of the algorithm (see [Algorithm Evolution](#algorithm-evolution)).

### Core Features

- **Global Lattice Fitting**: Instead of guessing the four board edges from the outermost Hough lines (fragile: border lines are often occluded by stones, or hijacked by window frames / table edges / wood grain), the algorithm extracts thin dark line structures, projects them onto each axis, and fits a **19-term arithmetic progression** (19 equally spaced lines) with a weighted RANSAC search. Even when a border line is 90% covered by stones, its position is recovered by extrapolating from interior lines. Off-lattice lines (e.g. a dark window frame around a screenshot) are automatically rejected as outliers.
- **Texture-Immune Line Extraction**: Grid lines are near-black while wood grain is only slightly darker than the board color. A single absolute darkness threshold separates them cleanly — where Canny / adaptive thresholding drowns in thousands of fake grain "lines". Stones are removed from the line mask by morphological erosion/dilation before projection.
- **Per-Pixel Voting Classification**: Each intersection is classified by counting dark pixels (black vote) and bright low-saturation pixels (white vote) inside a sampling window, with a majority rule. This is robust to specular highlights on black stones, last-move markers, and slightly off-center sampling — failure modes of the previous "mean HSV + fixed threshold" scheme. The white-stone saturation threshold adapts to the image (derived from the global saturation median).
- **Independent Cross-Check**: A Hough circle detector re-detects all stones independently. Any intersection where the two methods disagree is reported as *low confidence* and marked with a yellow diamond in the visualization, so you know exactly which points to verify by hand.
- **Correct SGF Generation**: Outputs the board as a standard `.sgf` file. SGF coordinates are the continuous letters `a`–`s` (the "skip I" convention only applies to human-readable board labels, not to the SGF format itself — an earlier version got this wrong, shifting the right half of the board by one column).
- **Visualization**: Saves an annotated `result.png` (and shows it in a window unless `--no-gui`) with standard Go coordinates (A–T, 1–19) for easy verification.

### Verified Accuracy

On the three test images included in `images/` (rendered board screenshots, including a 238-stone endgame position with heavily occluded border lines), the program recognizes **361/361 intersections correctly on every image**, byte-identical to a ground truth that was established by cross-validating two fully independent recognition methods.

## Getting Started

### Prerequisites

- A C++17 compliant compiler (e.g., MSVC, GCC, Clang)
- CMake (version 3.10 or higher)
- OpenCV (version 4.x recommended) - Pre-built libraries for your compiler are the easiest way to start.

> **Note (MSVC):** `main.cpp` contains UTF-8 comments and is saved **with a UTF-8 BOM** so MSVC parses it correctly on non-UTF-8 system code pages. If you strip the BOM, add the `/utf-8` compiler flag instead.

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

```sh
Go_img2sgfApp.exe [image_path] [--out-dir DIR] [--no-gui]
```

- `image_path` — the board image to process (defaults to the bundled test image).
- `--out-dir DIR` — where to write `output.sgf` and `result.png` (default: current directory).
- `--no-gui` — batch mode: skip the result window (useful for scripting / CI).

The console prints the detected position as ASCII, the stone counts, and a list of any low-confidence points flagged by the circle cross-check.

## Scope and Limitations

The algorithm is designed for and validated on **rendered boards / clean screenshots** (Go apps, review tools, book diagrams with wood-textured or plain backgrounds). Known limitations:

1.  **No perspective correction**: photos taken at an angle are out of scope for now. The lattice fit assumes horizontal/vertical grid lines. (A perspective pre-rectification stage could be added in front of the existing pipeline.)
2.  **19x19 boards only**: the lattice model is hardcoded to 19 lines.
3.  **Dark lines on a lighter board**: the absolute darkness threshold (gray < 150) assumes conventional board themes. Dark board themes (e.g. night-mode apps, slate boards) would need a different threshold or an adaptive scheme.
4.  **Real-world photos** (uneven lighting, shadows, reflective stones) remain the hard case for any hand-tuned pipeline — see the conclusion below.

## Algorithm Evolution

- **v1 (Hough boundary approach, see `main.cpp.backup` / git history)**: found the outermost horizontal/vertical Hough lines, treated them as the board border, perspective-warped, and split the board evenly. This worked when the border was clearly visible, but the "outermost line = border" assumption is structurally fragile: a dark window frame around a screenshot shifts the whole grid by half a cell, and a border line occluded by first-line stones makes the corner drift — one wrong line corrupts all 361 points. Classification by ROI-mean HSV with fixed thresholds was additionally vulnerable to highlights on glossy black stones.
- **v2 (experimental, lost)**: stone-first and clustered-line grid detection; failed on dense endgame positions.
- **v3 (current)**: global lattice fitting + voting classification + independent circle cross-check, as described above.

## Related Projects

- [imago](https://github.com/tomasmcz/imago) — optical position recognition for photos of real boards
- [img2sgf](https://github.com/hanysz/img2sgf) — printed diagrams / screenshots; also uses a "detect circles first, then find lines" strategy
- [image2sgf](https://github.com/noword/image2sgf), [gbr](https://github.com/skolchin/gbr), [GOimage2SGF](https://github.com/nickhuang99/GOimage2SGF)
- [Kifu-snap](https://www.remi-coulom.fr/kifu-snap/) — deep-learning based mobile app; the page maintains a comprehensive list of similar tools

### Conclusion of this Approach

This project demonstrates that a carefully structured traditional CV pipeline — one that fits a *global model* (the 19-line lattice) instead of chaining local heuristics, and that *cross-checks* its answer with an independent method instead of trusting a single detector — can reach 100% accuracy on clean rendered inputs.

For real-world photos, however, the limitations above still apply, which is why modern production-grade systems for this task often rely on **Deep Learning (CNN) models**: a CNN can learn invariance to lighting, stone texture, and background noise in a way that is extremely difficult to achieve with hand-tuned algorithms. This repository provides a solid traditional-CV baseline for understanding what such a model has to learn.
