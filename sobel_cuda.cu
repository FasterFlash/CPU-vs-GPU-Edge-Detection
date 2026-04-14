#include <iostream>
#include <vector>
#include <string>
#include <filesystem>
#include <chrono>
#include <fstream>
#include <cmath>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

using namespace std;

// ---------------- CUDA KERNEL ----------------
__global__ void sobel_kernel(unsigned char* input, unsigned char* output,
                             int width, int height, int threshold)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x <= 0 || y <= 0 || x >= width-1 || y >= height-1) return;

    int idx = y * width + x;

    int Gx[3][3] = {
        {-1,0,1}, {-2,0,2}, {-1,0,1}
    };

    int Gy[3][3] = {
        {-1,-2,-1}, {0,0,0}, {1,2,1}
    };

    float gx = 0, gy = 0;

    for(int i=-1;i<=1;i++){
        for(int j=-1;j<=1;j++){
            int pixel = input[(y+i)*width + (x+j)];
            gx += pixel * Gx[i+1][j+1];
            gy += pixel * Gy[i+1][j+1];
        }
    }

    float mag = sqrtf(gx*gx + gy*gy);

    output[idx] = (mag > threshold) ? 255 : 0;
}

// ---------------- CPU VERSION ----------------
void sobel_cpu(unsigned char* input, unsigned char* output,
               int width, int height, int threshold)
{
    int Gx[3][3] = {
        {-1,0,1}, {-2,0,2}, {-1,0,1}
    };

    int Gy[3][3] = {
        {-1,-2,-1}, {0,0,0}, {1,2,1}
    };

    for(int y=1; y<height-1; y++){
        for(int x=1; x<width-1; x++){

            float gx=0, gy=0;

            for(int i=-1;i<=1;i++){
                for(int j=-1;j<=1;j++){
                    int pixel = input[(y+i)*width + (x+j)];
                    gx += pixel * Gx[i+1][j+1];
                    gy += pixel * Gy[i+1][j+1];
                }
            }

            float mag = sqrt(gx*gx + gy*gy);
            output[y*width + x] = (mag > threshold) ? 255 : 0;
        }
    }
}

// ---------------- MAIN ----------------
int main()
{
    string input_folder = "images";
    string output_folder = "edges";
    int threshold = 25;

    ofstream csv("results.csv");
    csv << "image,pixels,cpu1,gpu_kernel,gpu_total,cpu2\n";

    vector<string> images = {
        "images/1.jpg",
        "images/2.jpg",
        "images/3.jpg",
        "images/4.jpg",
        "images/5.jpg"
    };

    for (auto & path : images)
    {
        string name = path.substr(path.find_last_of("/\\") + 1);

        int w, h, ch;
        unsigned char* img = stbi_load(path.c_str(), &w, &h, &ch, 1);

        int pixels = w * h;

        unsigned char* cpu_out = new unsigned char[pixels];
        unsigned char* cpu_out2 = new unsigned char[pixels];
        unsigned char* gpu_out = new unsigned char[pixels];

        // ---------------- CPU RUN 1 ----------------
        auto t1 = chrono::high_resolution_clock::now();
        sobel_cpu(img, cpu_out, w, h, threshold);
        auto t2 = chrono::high_resolution_clock::now();

        double cpu1 = chrono::duration<double>(t2 - t1).count();

        // ---------------- GPU ----------------
        unsigned char *d_in, *d_out;
        cudaMalloc(&d_in, pixels);
        cudaMalloc(&d_out, pixels);

        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);

        auto g1 = chrono::high_resolution_clock::now();

        cudaMemcpy(d_in, img, pixels, cudaMemcpyHostToDevice);

        dim3 block(16,16);
        dim3 grid((w+15)/16, (h+15)/16);

        cudaEventRecord(start);

        sobel_kernel<<<grid, block>>>(d_in, d_out, w, h, threshold);

        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        float kernel_time;
        cudaEventElapsedTime(&kernel_time, start, stop);

        cudaMemcpy(gpu_out, d_out, pixels, cudaMemcpyDeviceToHost);

        auto g2 = chrono::high_resolution_clock::now();
        double gpu_total = chrono::duration<double>(g2 - g1).count();

        // ---------------- CPU RUN 2 ----------------
        auto t3 = chrono::high_resolution_clock::now();
        sobel_cpu(img, cpu_out2, w, h, threshold);
        auto t4 = chrono::high_resolution_clock::now();

        double cpu2 = chrono::duration<double>(t4 - t3).count();

        // ---------------- SAVE IMAGE ----------------
        string out_path = output_folder + "/" + name;
        stbi_write_jpg(out_path.c_str(), w, h, 1, gpu_out, 100);

        // ---------------- PRINT ----------------
        cout << name << " | pixels: " << pixels
             << " | CPU1: " << cpu1
             << " | GPU kernel(ms): " << kernel_time
             << " | GPU total: " << gpu_total
             << " | CPU2: " << cpu2 << endl;

        csv << name << "," << pixels << "," << cpu1 << ","
            << kernel_time/1000.0 << "," << gpu_total << "," << cpu2 << "\n";

        cudaFree(d_in);
        cudaFree(d_out);
        stbi_image_free(img);
    }

    csv.close();
    return 0;
}