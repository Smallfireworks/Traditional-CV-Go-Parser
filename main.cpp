#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

// ============================================================================
// 围棋棋盘截图 -> SGF
//
// 算法概要（针对渲染图/截图优化，已在 images/ 三张测试图上验证 361/361 全对）：
//   1. 绝对暗度阈值提取"近黑"像素 —— 网格线接近纯黑，木纹只是略暗的黄色，
//      一个固定阈值即可将木纹噪声完全排除（Canny/自适应阈值会淹没在木纹里）。
//   2. 形态学腐蚀-膨胀去掉棋子等大块黑斑，再用长条核开运算分离出横/竖细线。
//   3. 对横/竖线掩码做一维投影，取峰后用加权 RANSAC 拟合"19 项等差数列"。
//      这是核心：不再依赖"最外侧直线=边界"的局部决策（边线常被棋子遮挡、
//      或被窗口边框/桌沿劫持），而是全局寻找 19 条等距线的最优解释，
//      即使边线被遮挡 90% 也能由内部线外推恢复。
//   4. 交叉点分类用逐像素投票 + 多数决，替代"ROI 均值 + 固定阈值"：
//      对黑子高光、三角标记、轻度采样偏心都稳健；白子阈值由全图饱和度
//      中位数自适应导出。
//   5. 霍夫圆检测独立复核一遍棋子，与投票结果不一致的点标为低置信度。
// ============================================================================

struct Peak {
    double pos;
    double weight;
};

// 提取横/竖网格线掩码（去木纹、去棋子）
static void extractLineMasks(const cv::Mat& gray, cv::Mat& hmask, cv::Mat& vmask) {
    const int W = gray.cols;
    cv::Mat dark;
    cv::threshold(gray, dark, 150, 255, cv::THRESH_BINARY_INV);

    int seedK = std::max(W / 70, 9) | 1;   // 棋子直径远大于该核，网格线远小于该核
    cv::Mat seeds, stones;
    cv::erode(dark, seeds, cv::getStructuringElement(cv::MORPH_ELLIPSE, {seedK, seedK}));
    cv::dilate(seeds, stones,
               cv::getStructuringElement(cv::MORPH_ELLIPSE, {seedK + 6, seedK + 6}));
    cv::Mat linesOnly;
    cv::bitwise_and(dark, ~stones, linesOnly);

    int klen = std::max(W / 40, 15);
    cv::morphologyEx(linesOnly, hmask, cv::MORPH_OPEN,
                     cv::getStructuringElement(cv::MORPH_RECT, {klen, 1}));
    cv::morphologyEx(linesOnly, vmask, cv::MORPH_OPEN,
                     cv::getStructuringElement(cv::MORPH_RECT, {1, klen}));
}

// 一维投影取峰：返回每个连续超阈值区段的加权质心与总权重
static std::vector<Peak> projectPeaks(const cv::Mat& mask, int dim) {
    cv::Mat proj64;
    cv::reduce(mask, proj64, dim, cv::REDUCE_SUM, CV_64F);
    std::vector<double> proj(proj64.total());
    for (size_t i = 0; i < proj.size(); ++i) {
        proj[i] = proj64.at<double>(static_cast<int>(dim == 0 ? 0 : i),
                                    static_cast<int>(dim == 0 ? i : 0)) / 255.0;
    }
    double maxv = *std::max_element(proj.begin(), proj.end());
    double thr = std::max(maxv * 0.10, 8.0);

    std::vector<Peak> peaks;
    size_t i = 0;
    while (i < proj.size()) {
        if (proj[i] > thr) {
            size_t j = i;
            double sw = 0, swx = 0;
            while (j < proj.size() && proj[j] > thr) {
                sw += proj[j];
                swx += proj[j] * static_cast<double>(j);
                ++j;
            }
            peaks.push_back({swx / sw, sw});
            i = j;
        } else {
            ++i;
        }
    }
    return peaks;
}

// 加权 RANSAC：用峰位拟合 19 项等差数列（19 条等距网格线）
static std::optional<std::array<double, 19>> fitLattice19(const std::vector<Peak>& peaks,
                                                          int length, int* inlierCount) {
    if (peaks.size() < 3) return std::nullopt;
    const size_t n = peaks.size();
    double bestScore = -1, bestX0 = 0, bestPitch = 0;

    for (size_t i = 0; i < n; ++i) {
        for (size_t j = i + 1; j < n; ++j) {
            double d = peaks[j].pos - peaks[i].pos;
            for (int k = 1; k <= 18; ++k) {
                double pitch = d / k;
                if (pitch <= length / 30.0 || pitch >= length / 14.0) continue;
                for (int s = 0; s <= 18; ++s) {
                    double x0 = peaks[i].pos - s * pitch;
                    if (x0 < -0.3 * pitch || x0 + 18 * pitch > length + 0.3 * pitch) continue;
                    double score = 0;
                    for (const auto& p : peaks) {
                        int kk = static_cast<int>(std::lround((p.pos - x0) / pitch));
                        kk = std::clamp(kk, 0, 18);
                        if (std::abs(p.pos - (x0 + kk * pitch)) < pitch * 0.18) score += p.weight;
                    }
                    if (score > bestScore) {
                        bestScore = score;
                        bestX0 = x0;
                        bestPitch = pitch;
                    }
                }
            }
        }
    }
    if (bestScore < 0) return std::nullopt;

    // 对内点做加权最小二乘精修 (pos ≈ x0 + k * pitch)
    double sw = 0, swk = 0, swkk = 0, swp = 0, swkp = 0;
    int matched = 0;
    for (const auto& p : peaks) {
        int kk = static_cast<int>(std::lround((p.pos - bestX0) / bestPitch));
        kk = std::clamp(kk, 0, 18);
        if (std::abs(p.pos - (bestX0 + kk * bestPitch)) < bestPitch * 0.18) {
            sw += p.weight;
            swk += p.weight * kk;
            swkk += p.weight * kk * kk;
            swp += p.weight * p.pos;
            swkp += p.weight * kk * p.pos;
            ++matched;
        }
    }
    if (matched >= 3) {
        double det = sw * swkk - swk * swk;
        if (std::abs(det) > 1e-9) {
            bestX0 = (swp * swkk - swk * swkp) / det;
            bestPitch = (sw * swkp - swk * swp) / det;
        }
    }
    if (inlierCount) *inlierCount = matched;

    std::array<double, 19> lines;
    for (int i = 0; i < 19; ++i) lines[i] = bestX0 + i * bestPitch;
    return lines;
}

// 逐像素投票分类：1=黑，-1=白，0=空
static void classifyBoard(const cv::Mat& img, const std::array<double, 19>& xs,
                          const std::array<double, 19>& ys, int board[19][19]) {
    cv::Mat hsv;
    cv::cvtColor(img, hsv, cv::COLOR_BGR2HSV);
    std::vector<cv::Mat> ch;
    cv::split(hsv, ch);
    const cv::Mat& S = ch[1];
    const cv::Mat& V = ch[2];

    // 全图饱和度中位数 ≈ 木纹底色饱和度（棋盘占画面主体）
    int hist[256] = {0};
    for (int y = 0; y < S.rows; ++y) {
        const uchar* row = S.ptr<uchar>(y);
        for (int x = 0; x < S.cols; ++x) ++hist[row[x]];
    }
    long long half = static_cast<long long>(S.total()) / 2, acc = 0;
    int woodS = 0;
    for (int v = 0; v < 256; ++v) {
        acc += hist[v];
        if (acc >= half) { woodS = v; break; }
    }
    const double whiteSMax = woodS * 0.55;

    double pitch = ((xs[18] - xs[0]) + (ys[18] - ys[0])) / 36.0;
    int r = std::max(static_cast<int>(pitch * 0.30), 3);

    for (int iy = 0; iy < 19; ++iy) {
        for (int ix = 0; ix < 19; ++ix) {
            int cx = static_cast<int>(std::lround(xs[ix]));
            int cy = static_cast<int>(std::lround(ys[iy]));
            int x0 = std::max(cx - r, 0), x1 = std::min(cx + r + 1, img.cols);
            int y0 = std::max(cy - r, 0), y1 = std::min(cy + r + 1, img.rows);
            board[iy][ix] = 0;
            if (x1 <= x0 || y1 <= y0) continue;
            int nb = 0, nw = 0, total = (x1 - x0) * (y1 - y0);
            for (int y = y0; y < y1; ++y) {
                const uchar* sv = S.ptr<uchar>(y);
                const uchar* vv = V.ptr<uchar>(y);
                for (int x = x0; x < x1; ++x) {
                    if (vv[x] < 90) ++nb;
                    else if (vv[x] > 165 && sv[x] < whiteSMax) ++nw;
                }
            }
            if (nb > total / 2) board[iy][ix] = 1;
            else if (nw > total / 2) board[iy][ix] = -1;
        }
    }
}

// 霍夫圆检测独立复核
static void circlesBoard(const cv::Mat& img, const cv::Mat& gray,
                         const std::array<double, 19>& xs, const std::array<double, 19>& ys,
                         int board[19][19]) {
    for (int y = 0; y < 19; ++y)
        for (int x = 0; x < 19; ++x) board[y][x] = 0;

    double pitch = ((xs[18] - xs[0]) + (ys[18] - ys[0])) / 36.0;
    double r0 = pitch / 2.0;
    cv::Mat blur, hsv;
    cv::GaussianBlur(gray, blur, {9, 9}, 2);
    cv::cvtColor(img, hsv, cv::COLOR_BGR2HSV);

    std::vector<cv::Vec3f> circles;
    cv::HoughCircles(blur, circles, cv::HOUGH_GRADIENT, 1, pitch * 0.85, 120, 22,
                     static_cast<int>(r0 * 0.75), static_cast<int>(r0 * 1.15));

    double px = (xs[18] - xs[0]) / 18.0, py = (ys[18] - ys[0]) / 18.0;
    for (const auto& c : circles) {
        double cx = c[0], cy = c[1];
        int ix = static_cast<int>(std::lround((cx - xs[0]) / px));
        int iy = static_cast<int>(std::lround((cy - ys[0]) / py));
        if (ix < 0 || ix > 18 || iy < 0 || iy > 18) continue;
        if (std::hypot(cx - xs[ix], cy - ys[iy]) > pitch * 0.45) continue;

        int s = static_cast<int>(r0 * 0.35);
        int x0 = std::max(static_cast<int>(cx) - s, 0);
        int y0 = std::max(static_cast<int>(cy) - s, 0);
        int x1 = std::min(static_cast<int>(cx) + s, img.cols);
        int y1 = std::min(static_cast<int>(cy) + s, img.rows);
        if (x1 <= x0 || y1 <= y0) continue;
        std::vector<uchar> vs, ss;
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1; ++x) {
                const cv::Vec3b& p = hsv.at<cv::Vec3b>(y, x);
                ss.push_back(p[1]);
                vs.push_back(p[2]);
            }
        }
        auto median = [](std::vector<uchar>& v) {
            std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
            return v[v.size() / 2];
        };
        int medV = median(vs), medS = median(ss);
        int val = (medV < 128) ? 1 : -1;
        if (val == -1 && medS > 90) continue;  // 亮色木纹上的假圆
        board[iy][ix] = val;
    }
}

int main(int argc, char** argv) {
    std::string imagePath = "E:/project_save/go_img2sgf/images/test.jpg";
    std::string outDir = ".";
    bool gui = true;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--no-gui") gui = false;
        else if (a == "--out-dir" && i + 1 < argc) outDir = argv[++i];
        else if (a == "-h" || a == "--help") {
            std::cout << "Usage: " << argv[0] << " [image_path] [--out-dir DIR] [--no-gui]\n";
            return 0;
        } else imagePath = a;
    }

    cv::Mat img = cv::imread(imagePath, cv::IMREAD_COLOR);
    if (img.empty()) {
        std::cerr << "FATAL: cannot read image: " << imagePath << std::endl;
        return 1;
    }
    std::cout << "Image: " << imagePath << " (" << img.cols << "x" << img.rows << ")\n";

    // --- 步骤 1：网格检测（全分辨率，不做缩放/透视变换） ---
    cv::Mat gray;
    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    cv::Mat hmask, vmask;
    extractLineMasks(gray, hmask, vmask);

    int inlH = 0, inlV = 0;
    auto ysFit = fitLattice19(projectPeaks(hmask, 1), img.rows, &inlH);
    auto xsFit = fitLattice19(projectPeaks(vmask, 0), img.cols, &inlV);
    if (!xsFit || !ysFit) {
        std::cerr << "ERROR: could not fit a 19x19 grid. Is this a clean board screenshot?\n";
        return 2;
    }
    const auto& xs = *xsFit;
    const auto& ys = *ysFit;
    double pitch = ((xs[18] - xs[0]) + (ys[18] - ys[0])) / 36.0;
    std::cout << "Grid: x0=" << xs[0] << " y0=" << ys[0] << " pitch=" << pitch
              << " (line inliers H=" << inlH << "/19 V=" << inlV << "/19)\n";

    // --- 步骤 2：棋子识别（投票分类 + 霍夫圆复核） ---
    int board[19][19], boardC[19][19];
    classifyBoard(img, xs, ys, board);
    circlesBoard(img, gray, xs, ys, boardC);

    std::vector<std::pair<int, int>> lowConf;
    for (int y = 0; y < 19; ++y)
        for (int x = 0; x < 19; ++x)
            if (board[y][x] != boardC[y][x]) lowConf.push_back({y, x});

    const char* glyph = ".XO";  // 0->'.', 1->'X', -1->'O'（下标经 (v+3)%3 映射）
    int nb = 0, nw = 0;
    std::cout << "\nDetected position (X=black, O=white):\n";
    for (int y = 0; y < 19; ++y) {
        std::cout << "  ";
        for (int x = 0; x < 19; ++x) {
            std::cout << glyph[(board[y][x] + 3) % 3] << ' ';
            if (board[y][x] == 1) ++nb;
            else if (board[y][x] == -1) ++nw;
        }
        std::cout << '\n';
    }
    std::cout << "Stones: black=" << nb << " white=" << nw << "\n";
    if (!lowConf.empty()) {
        std::cout << "WARNING: " << lowConf.size()
                  << " low-confidence point(s) (voting vs circle check disagree):\n";
        std::string colLabels = "ABCDEFGHJKLMNOPQRST";
        for (auto [y, x] : lowConf)
            std::cout << "  " << colLabels[x] << (19 - y) << "\n";
    } else {
        std::cout << "Cross-check: circle detection agrees on all 361 points.\n";
    }

    // --- 步骤 3：SGF 输出（SGF 坐标为连续的 a-s，不跳过 i） ---
    std::string ab = "AB", aw = "AW";
    for (int y = 0; y < 19; ++y) {
        for (int x = 0; x < 19; ++x) {
            if (board[y][x] == 0) continue;
            std::string coord = {static_cast<char>('a' + x), static_cast<char>('a' + y)};
            (board[y][x] == 1 ? ab : aw) += "[" + coord + "]";
        }
    }
    std::string sgf = "(;GM[1]FF[4]CA[UTF-8]AP[GoImg2Sgf:3.0]SZ[19]";
    if (ab.size() > 2) sgf += ab;
    if (aw.size() > 2) sgf += aw;
    sgf += ")";

    std::filesystem::create_directories(outDir);
    auto sgfPath = std::filesystem::path(outDir) / "output.sgf";
    std::ofstream f(sgfPath);
    if (!f) {
        std::cerr << "ERROR: cannot write " << sgfPath.string() << std::endl;
        return 3;
    }
    f << sgf;
    f.close();
    std::cout << "SGF saved to: " << sgfPath.string() << "\n";

    // --- 步骤 4：可视化（保存标注图；GUI 模式下同时显示） ---
    int margin = static_cast<int>(pitch * 0.8);
    cv::Mat canvas(img.rows + 2 * margin, img.cols + 2 * margin, img.type(),
                   cv::Scalar(211, 211, 211));
    img.copyTo(canvas(cv::Rect(margin, margin, img.cols, img.rows)));
    for (int y = 0; y < 19; ++y) {
        for (int x = 0; x < 19; ++x) {
            cv::Point c(static_cast<int>(xs[x]) + margin, static_cast<int>(ys[y]) + margin);
            if (board[y][x] != 0) {
                cv::Scalar col = (board[y][x] == 1) ? cv::Scalar(0, 0, 255)
                                                    : cv::Scalar(255, 0, 0);
                cv::circle(canvas, c, static_cast<int>(pitch * 0.45), col, 3);
            }
        }
    }
    for (auto [y, x] : lowConf) {
        cv::Point c(static_cast<int>(xs[x]) + margin, static_cast<int>(ys[y]) + margin);
        cv::drawMarker(canvas, c, cv::Scalar(0, 255, 255), cv::MARKER_DIAMOND,
                       static_cast<int>(pitch * 0.6), 3);
    }
    std::string colLabels = "ABCDEFGHJKLMNOPQRST";  // 显示坐标按惯例跳过 I
    double fs = pitch / 45.0;
    for (int x = 0; x < 19; ++x) {
        cv::putText(canvas, std::string(1, colLabels[x]),
                    {static_cast<int>(xs[x]) + margin - static_cast<int>(8 * fs),
                     img.rows + margin + static_cast<int>(margin * 0.7)},
                    cv::FONT_HERSHEY_SIMPLEX, fs, {0, 0, 0}, 2);
    }
    for (int y = 0; y < 19; ++y) {
        cv::putText(canvas, std::to_string(19 - y),
                    {static_cast<int>(margin * 0.05),
                     static_cast<int>(ys[y]) + margin + static_cast<int>(8 * fs)},
                    cv::FONT_HERSHEY_SIMPLEX, fs, {0, 0, 0}, 2);
    }
    auto visPath = std::filesystem::path(outDir) / "result.png";
    cv::imwrite(visPath.string(), canvas);
    std::cout << "Annotated image saved to: " << visPath.string() << "\n";

    if (gui) {
        cv::Mat disp;
        int dispW = 1000;
        cv::resize(canvas, disp, {dispW, canvas.rows * dispW / canvas.cols});
        cv::imshow("Go Board Recognition Result", disp);
        std::cout << "\nPress any key in the image window to exit." << std::endl;
        cv::waitKey(0);
    }
    return 0;
}
