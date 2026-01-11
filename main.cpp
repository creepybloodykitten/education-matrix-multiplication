#include <iostream>
#include <random>
#include <cstdint>
#include <immintrin.h>
#include <chrono>
#include <CL/cl.h>
#include <cstring>

// макрос для проверки ошибок OpenCL
#define CHECK_ERR(err, msg) if(err != CL_SUCCESS) { std::cerr << "Error: " << msg << " (" << err << ")" << std::endl; exit(1); }

void scalar_mul(int N,int16_t *A,int16_t *B,int16_t *C)
{
    for (int i = 0; i < N; ++i) // Проход по строкам матрицы a
    {        
        for (int j = 0; j < N; ++j) // Проход по столбцам матрицы b
        {      
            int16_t sum = 0;         
            for (int k = 0; k < N; ++k) 
            {  
                // a берем по строке i, b берем по столбцу j
                sum += A[i * N + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

void simd_mul(int N,int16_t *A,int16_t *B,int16_t *C)
{
    std::memset(C, 0, N * N * sizeof(int16_t));
    // Используем порядок циклов i -> k -> j
    // Это быстрее классического i->j->k, так как мы идем по памяти последовательно(для использования simd)
    //считаем матрицу C не точечно а сразу всю строку
    for (int i = 0; i < N; ++i) 
    {
        for (int k = 0; k < N; ++k) 
        {
            // размножаем одно число а на весь вектор
            // A[i][k] 
            __m128i a_vec = _mm_set1_epi16(A[i * N + k]);

            // проход по строке B (которая соответствует столбцам в логике матриц) шагами по 8
            for (int j = 0; j < N; j += 8) 
            {
                // загрузка 8 чисел из строки B: B[k][j...j+7]
                __m128i b_vec = _mm_loadu_si128((__m128i*)&B[k * N + j]);

                // загрузка текущих накопленных значений из C: C[i][j...j+7]
                __m128i c_vec = _mm_loadu_si128((__m128i*)&C[i * N + j]);

                // A[i][k] * B[k][j]
                // _mm_mullo_epi16 сохраняет младшие 16 бит, ровно то переполнение
                __m128i prod = _mm_mullo_epi16(a_vec, b_vec);

                // складываем с тем, что уже было в C
                // _mm_add_epi16 также работает с int16 и допускает переполнение
                c_vec = _mm_add_epi16(c_vec, prod);

                // сохраняем результат обратно в C
                _mm_storeu_si128((__m128i*)&C[i * N + j], c_vec);
            }
        }
    }
}

const char* kernelSource = R"(
__kernel void vecMul(int N, __global const short* A, __global const short* B, __global short* C) 
{
    // Получаем индексы текущего потока в 2D сетке
    int col = get_global_id(0); // j
    int row = get_global_id(1); // i

    // Проверка границ (важно, если N не кратно размеру рабочей группы)
    if (row < N && col < N) {
        short sum = 0;
        // Вычисляем скалярное произведение для точки C[row][col]
        for (int k = 0; k < N; ++k) {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}
)";

void test(int N,int16_t *C,int16_t *C_vec,int16_t *C_gpu)
{
    size_t num_to_show=5;
    for(int i=0;i<N;i++)
    {
        for(int j=0;j<N;j++)
        {
            if(j<num_to_show&&i==0)   std::cout<<"C["<<i<<"]["<<j<<"]="<<C[i*N+j]<<"   C_vec["<<i<<"]["<<j<<"]="<<C_vec[i*N+j]<<"   C_gpu["<<i<<"]["<<j<<"]="<<C_gpu[i*N+j]<<std::endl;
            if(C[i*N+j]!=C_vec[i*N+j]||C_gpu[i*N+j]!=C[i*N+j]||C_gpu[i*N+j]!=C_vec[i*N+j])
            {
                std::cout<<"NOT THE SAME ARR";
                return;
            }
        } 
    }
    std::cout<<"ARR ARE THE SAME";
    return;
}



int main()
{
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<int> dist(INT16_MIN, INT16_MAX);
    //int N=8;
    int N=4096;
    
    int16_t *A = new int16_t[N * N];
    int16_t *B = new int16_t[N * N];
    int16_t *C_scal = new int16_t[N * N];
    int16_t *C_vec = new int16_t[N * N];
    int16_t *C_gpu = new int16_t[N * N];
    int total_elements = N * N;
    for (int i = 0; i < N; ++i) 
    {
        for (int j = 0; j < N; ++j) 
        {
            A[i * N + j] = dist(gen);
            B[i * N + j] = dist(gen); 
            C_scal[i * N + j] = 0; 
            C_vec[i * N + j] = 0; 
            C_gpu[i * N + j] = 0;  
        }
    }


    auto start_scal = std::chrono::high_resolution_clock::now();
    scalar_mul(N,A,B,C_scal);
    auto end_scal = std::chrono::high_resolution_clock::now();
    auto duration_scal = std::chrono::duration_cast<std::chrono::microseconds>(end_scal - start_scal);

    auto start_vec = std::chrono::high_resolution_clock::now();
    simd_mul(N,A,B,C_vec);
    auto end_vec = std::chrono::high_resolution_clock::now();
    auto duration_vec = std::chrono::duration_cast<std::chrono::microseconds>(end_vec - start_vec);

    
    
    //GPU-opencl
    /*
    В OpenCL нет цикла for по элементам массива.
    Вместо этого создается сетка потоков (Grid), 
    где каждый поток выполняет одну и ту же программу (Kernel), 
    но с разными данными*/
    size_t bytes = total_elements * sizeof(int16_t);
    cl_int err;
    cl_platform_id platform;
    cl_device_id device;
    cl_uint numPlatforms;
    err = clGetPlatformIDs(1, &platform, &numPlatforms);
    CHECK_ERR(err, "Getting Platform");
    err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, NULL);
    if(err != CL_SUCCESS) {
        std::cout << "GPU not found, trying CPU..." << std::endl;
        clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, 1, &device, NULL);
    }
    char deviceName[128];
    clGetDeviceInfo(device, CL_DEVICE_NAME, 128, deviceName, NULL);
    std::cout << "Using Device: " << deviceName << std::endl;


    // создание контекста и очередь команд
    cl_context context = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
    cl_command_queue queue = clCreateCommandQueue(context, device, 0, &err);

    // компиляция ядра
    cl_program program = clCreateProgramWithSource(context, 1, &kernelSource, NULL, &err);
    err = clBuildProgram(program, 1, &device, NULL, NULL, NULL);
    if (err != CL_SUCCESS) {
        size_t len;
        char buffer[2048];
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, sizeof(buffer), buffer, &len);
        std::cerr << "Build Log: " << buffer << std::endl;
        exit(1);
    }
    cl_kernel kernel = clCreateKernel(program, "vecMul", &err);

    auto start_gpu = std::chrono::high_resolution_clock::now();
    // выделение памяти на gpu(vram)
    cl_mem d_A = clCreateBuffer(context, CL_MEM_READ_ONLY, bytes, NULL, &err);
    cl_mem d_B = clCreateBuffer(context, CL_MEM_READ_ONLY, bytes, NULL, &err);
    cl_mem d_C = clCreateBuffer(context, CL_MEM_WRITE_ONLY, bytes, NULL, &err);

    // копируем данные из RAM в VRAM через шину PCIe
    err = clEnqueueWriteBuffer(queue, d_A, CL_TRUE, 0, bytes, A, 0, NULL, NULL);
    err = clEnqueueWriteBuffer(queue, d_B, CL_TRUE, 0, bytes, B, 0, NULL, NULL);

    // запуск ядра
    err = clSetKernelArg(kernel, 0, sizeof(int), &N);
    err = clSetKernelArg(kernel, 1, sizeof(cl_mem), &d_A);
    err = clSetKernelArg(kernel, 2, sizeof(cl_mem), &d_B);
    err = clSetKernelArg(kernel, 3, sizeof(cl_mem), &d_C);
    
    //определяем размер сетки
    size_t globalSize[2] = { (size_t)N, (size_t)N };

    // запуск N*N потоков, каждый поток выполняет функцию vecMul.
    err = clEnqueueNDRangeKernel(queue, kernel, 2, NULL, globalSize, NULL, 0, NULL, NULL);
    CHECK_ERR(err, "Kernel Execution");

    // ждем завершения вычислений
    clFinish(queue);

    // 7. копирование обратно (Device -> Host)
    err = clEnqueueReadBuffer(queue, d_C, CL_TRUE, 0, bytes, C_gpu, 0, NULL, NULL);

    auto end_gpu = std::chrono::high_resolution_clock::now();
    auto duration_gpu = std::chrono::duration_cast<std::chrono::microseconds>(end_gpu - start_gpu);

    std::cout<<"Time elapsed:"<<std::endl;
    std::cout<<"scalar_mul: "<<duration_scal.count()<<" ms"<<std::endl;
    std::cout<<"vec_mul: "<<duration_vec.count()<<" ms"<<std::endl;
    std::cout<<"gpu_mul: "<<duration_gpu.count()<<" ms"<<std::endl<<std::endl;
    test(N,C_scal,C_vec,C_gpu);

    //очистка
    clReleaseMemObject(d_A); clReleaseMemObject(d_B); clReleaseMemObject(d_C);
    clReleaseProgram(program); clReleaseKernel(kernel);
    clReleaseCommandQueue(queue); clReleaseContext(context);
    delete[] A;
    delete[] B;
    delete[] C_scal;
    delete[] C_vec;
    delete[] C_gpu;


}
