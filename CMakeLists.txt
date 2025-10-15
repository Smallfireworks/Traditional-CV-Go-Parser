# 1. 设置CMake的最低版本要求
cmake_minimum_required(VERSION 3.10)

# 2. 定义项目名称和版本
project(Go_img2sgf VERSION 1.0)

# 3. 指定C++语言标准为C++17
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 4. 给CMake一个提示，告诉它你的OpenCV安装在哪里
set(OpenCV_DIR "E:/dev/opencv/build")

# 5. 查找OpenCV库，并要求必须找到 (REQUIRED)
find_package(OpenCV REQUIRED)

# 6. 【调试信息】如果找到了OpenCV，打印出版本号等信息
if(OpenCV_FOUND)
    message(STATUS "OpenCV version found: ${OpenCV_VERSION}")
    message(STATUS "OpenCV library files: ${OpenCV_LIBS}")
endif()

# 7. 定义你的可执行文件目标
#    这个命令必须在 target_* 命令之前
add_executable(Go_img2sgfApp main.cpp)

# 8. 为目标添加OpenCV的头文件搜索路径
target_include_directories(Go_img2sgfApp PRIVATE ${OpenCV_INCLUDE_DIRS})

# 9. 将目标与OpenCV的库文件链接起来
target_link_libraries(Go_img2sgfApp PRIVATE ${OpenCV_LIBS})