#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <iostream>
#include <vector>
#include <algorithm>
#include <string>
#include <numeric>
#include <cmath>
#include <iomanip>
#include <fstream>

// 辅助结构体，用于存储直线及其属性
struct Line {
    cv::Point p1, p2;
    double angle;
    double position; // 对于水平线是y，对于垂直线是x
};

// 辅助函数：计算两条直线的交点
bool calculateIntersection(const Line& l1, const Line& l2, cv::Point2f& intersection) {
    float x1 = l1.p1.x, y1 = l1.p1.y;
    float x2 = l1.p2.x, y2 = l1.p2.y;
    float x3 = l2.p1.x, y3 = l2.p1.y;
    float x4 = l2.p2.x, y4 = l2.p2.y;

    float den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4);
    if (std::abs(den) < 1e-6) { // 平行线
        return false;
    }

    float t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den;
    intersection.x = x1 + t * (x2 - x1);
    intersection.y = y1 + t * (y2 - y1);
    
    return true;
}

int main(int argc, char** argv) {
    // --- 步骤 1：加载图片 ---
    std::string image_path = "E:/project_save/go_img2sgf/images/test.jpg"; // 默认图片路径
    if (argc > 1) {
        image_path = argv[1]; // 允许从命令行拖入图片
        std::cout << "Loading image from command line argument: " << image_path << std::endl;
    }

    cv::Mat img = cv::imread(image_path, cv::IMREAD_COLOR);

    if (img.empty()) {
        std::cerr << "\nFATAL ERROR: Could not read the image." << std::endl;
        std::cerr << "Path checked: " << image_path << std::endl;
        std::cerr << "Please ensure the path is correct and the file is a valid image." << std::endl;
        std::cerr << "\nPress any key to exit..." << std::endl;
        cv::waitKey(0);
        return 1;
    }

    cv::Mat resized_img;
    int new_width = 800;
    int new_height = static_cast<int>((static_cast<double>(img.rows) / img.cols) * new_width);
    cv::resize(img, resized_img, cv::Size(new_width, new_height), 0, 0, cv::INTER_AREA);

    // --- 步骤 2：使用霍夫变换寻找棋盘边界 ---
    cv::Mat gray_img, blurred_img, edges;
    cv::cvtColor(resized_img, gray_img, cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(gray_img, blurred_img, cv::Size(5, 5), 0);
    cv::Canny(blurred_img, edges, 50, 150, 3);
    
    std::vector<cv::Vec4i> all_lines;
    // 使用稍宽松的参数以适应更多情况
    cv::HoughLinesP(edges, all_lines, 1, CV_PI / 180, 100, new_width / 6.0, 15);

    std::vector<Line> horizontal_lines, vertical_lines;
    for (const auto& line_vec : all_lines) {
        Line line;
        line.p1 = cv::Point(line_vec[0], line_vec[1]);
        line.p2 = cv::Point(line_vec[2], line_vec[3]);
        line.angle = std::atan2(line.p2.y - line.p1.y, line.p2.x - line.p1.x) * 180.0 / CV_PI;

        if (std::abs(line.angle) < 20) { // 水平线
            line.position = (line.p1.y + line.p2.y) / 2.0;
            horizontal_lines.push_back(line);
        } else if (std::abs(std::abs(line.angle) - 90) < 20) { // 垂直线
            line.position = (line.p1.x + line.p2.x) / 2.0;
            vertical_lines.push_back(line);
        }
    }

    if (horizontal_lines.size() < 2 || vertical_lines.size() < 2) {
        std::cerr << "Error: Not enough horizontal or vertical lines found to define the board." << std::endl;
        std::cerr << "This can happen if the board edges are very blurry, low contrast, or heavily obstructed." << std::endl;
        cv::imshow("Debug - Canny Edges (Failed)", edges);
        cv::waitKey(0);
        return 1;
    }

    auto top_line = *std::min_element(horizontal_lines.begin(), horizontal_lines.end(), [](const Line& a, const Line& b){ return a.position < b.position; });
    auto bottom_line = *std::max_element(horizontal_lines.begin(), horizontal_lines.end(), [](const Line& a, const Line& b){ return a.position < b.position; });
    auto left_line = *std::min_element(vertical_lines.begin(), vertical_lines.end(), [](const Line& a, const Line& b){ return a.position < b.position; });
    auto right_line = *std::max_element(vertical_lines.begin(), vertical_lines.end(), [](const Line& a, const Line& b){ return a.position < b.position; });

    // --- 步骤 3：计算角点 ---
    std::vector<cv::Point2f> corners(4);
    if (!calculateIntersection(top_line, left_line, corners[0]) ||
        !calculateIntersection(top_line, right_line, corners[1]) ||
        !calculateIntersection(bottom_line, right_line, corners[2]) ||
        !calculateIntersection(bottom_line, left_line, corners[3])) {
        std::cerr << "Error: Could not calculate the intersection points of the boundary lines. Lines may be parallel." << std::endl;
        return 1;
    }
    
    // --- 步骤 4：透视变换 ---
    float board_size = 600.0f;
    std::vector<cv::Point2f> target_corners = {{0.0f, 0.0f}, {board_size, 0.0f}, {board_size, board_size}, {0.0f, board_size}};
    cv::Mat transform_matrix = cv::getPerspectiveTransform(corners, target_corners);
    cv::Mat warped_board;
    cv::warpPerspective(resized_img, warped_board, transform_matrix, cv::Size(board_size, board_size));

    // --- 步骤 5: 数学推导网格线坐标 ---
    std::vector<float> final_h_lines(19);
    std::vector<float> final_v_lines(19);
    float spacing = board_size / 18.0f;
    for (int i = 0; i < 19; ++i) {
        final_h_lines[i] = i * spacing;
        final_v_lines[i] = i * spacing;
    }

    // --- 步骤 6：棋子识别 ---
    cv::Mat hsv_board;
    cv::cvtColor(warped_board, hsv_board, cv::COLOR_BGR2HSV);
    int roi_radius = static_cast<int>((board_size / 18.0f) / 3.5f);
    const int BLACK_V_MAX = 100; 
    const int WHITE_S_MAX = 70;
    std::vector<std::vector<int>> board_state(19, std::vector<int>(19, 0));
    for (size_t y = 0; y < 19; ++y) {
        for (size_t x = 0; x < 19; ++x) {
            int center_x = static_cast<int>(final_v_lines[x]);
            int center_y = static_cast<int>(final_h_lines[y]);
            cv::Rect roi_rect(center_x - roi_radius, center_y - roi_radius, roi_radius * 2, roi_radius * 2);
            roi_rect &= cv::Rect(0, 0, hsv_board.cols, hsv_board.rows);
            if(roi_rect.width == 0 || roi_rect.height == 0) continue;
            cv::Scalar mean_hsv = cv::mean(hsv_board(roi_rect));
            if (mean_hsv[2] < BLACK_V_MAX) { board_state[y][x] = 1; }
            else if (mean_hsv[1] < WHITE_S_MAX) { board_state[y][x] = -1; }
        }
    }
    
    // --- 步骤 7：规范化可视化与 SGF 文件输出 ---
    int margin = 40;
    cv::Mat final_image(warped_board.rows + margin * 2, warped_board.cols + margin * 2, warped_board.type(), cv::Scalar(211, 211, 211));
    cv::Rect roi(margin, margin, warped_board.cols, warped_board.rows);
    warped_board.copyTo(final_image(roi));
    std::string x_labels = "ABCDEFGHJKLMNOPQRST";
    for (size_t y = 0; y < 19; ++y) {
        for (size_t x = 0; x < 19; ++x) {
            if (board_state[y][x] != 0) {
                int center_x = static_cast<int>(final_v_lines[x]) + margin;
                int center_y = static_cast<int>(final_h_lines[y]) + margin;
                cv::Scalar color = (board_state[y][x] == 1) ? cv::Scalar(0, 0, 255) : cv::Scalar(255, 0, 0);
                cv::circle(final_image, cv::Point(center_x, center_y), roi_radius + 3, color, 2);
            }
        }
    }
    for (size_t x = 0; x < 19; ++x) {
        int pos_x = static_cast<int>(final_v_lines[x]) + margin;
        int pos_y = warped_board.rows + margin + 25;
        std::string label = std::string(1, x_labels[x]);
        cv::putText(final_image, label, cv::Point(pos_x - 5, pos_y), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 0, 0), 2);
    }
    for (size_t y = 0; y < 19; ++y) {
        int pos_x = 15;
        int pos_y = static_cast<int>(final_h_lines[y]) + margin + 5;
        std::string label = std::to_string(19 - y);
        cv::putText(final_image, label, cv::Point(pos_x, pos_y), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 0, 0), 2);
    }
    
    cv::imshow("Final Professional Result", final_image);
    
    std::string sgf_header = "(;GM[1]FF[4]CA[UTF-8]AP[GoImg2Sgf:1.0]SZ[19]";
    std::string sgf_black_stones = "AB";
    std::string sgf_white_stones = "AW";
    bool has_black = false, has_white = false;
    for (int y = 0; y < 19; ++y) {
        for (int x = 0; x < 19; ++x) {
            if (board_state[y][x] != 0) {
                char col = 'a' + x;
                if (x >= 8) col++;
                char row = 'a' + y;
                if (board_state[y][x] == 1) {
                    sgf_black_stones += "[" + std::string(1, col) + std::string(1, row) + "]";
                    has_black = true;
                } else {
                    sgf_white_stones += "[" + std::string(1, col) + std::string(1, row) + "]";
                    has_white = true;
                }
            }
        }
    }
    std::string final_sgf = sgf_header;
    if (has_black) final_sgf += sgf_black_stones;
    if (has_white) final_sgf += sgf_white_stones;
    final_sgf += ")";
    
    std::string output_filename = "output.sgf";
    std::ofstream sgf_file(output_filename);
    if (sgf_file.is_open()) {
        sgf_file << final_sgf;
        sgf_file.close();
        std::cout << "SGF file successfully saved to: " << output_filename << std::endl;
    } else {
        std::cerr << "Error: Could not open the file to save SGF." << std::endl;
    }

    std::cout << "\nProcessing finished. Press any key in an image window to exit." << std::endl;
    cv::waitKey(0);
    return 0;
}