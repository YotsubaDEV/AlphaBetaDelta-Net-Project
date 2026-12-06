#include <vector>
#include <cmath>
#include <iostream>
#include <execution>
#include <numeric>
#include <algorithm>
#include <print>
#include <windows.h>
using namespace std;
constexpr int d_model=768;
constexpr int d_ff=768*8/3;
constexpr int n_heads=16;
constexpr int d_heads=d_model/n_heads;
void rmsnorm1d(vector<float>& x, const vector<float>& w, float eps = 1e-5f){
    float sum=transform_reduce(x.begin(),x.end(),0.0f,plus<>(),[](float x_i){return x_i*x_i;});
    size_t size=x.size();
    float rms=sqrt(sum/size+eps);
    float inv_rms=1.0f/rms;
    for(size_t i=0;i<size;i++){
        x[i]=x[i]*inv_rms*w[i];
    }
}
void rmsnorm2d(vector<float>& x, const vector<float>& w, float eps = 1e-5f){
    //chưa code :))
    
}
int main(){
    SetConsoleOutputCP(CP_UTF8);
    cout<<"kết quả thử nghiệm rmsnorm1d:"<<'\n';
    vector<float> x_1d={1.0f, 2.0f};
    vector<float> w={1.0f, 1.0f};
    rmsnorm1d(x_1d,w);
    for(size_t i=0;i<x_1d.size();i++){
        float val=x_1d[i];
        print("| {} ",val);
    }
    print("| \n");
    vector<float>().swap(x_1d);
    vector<float> x_2d={1.0f, 2.0f, 0.5f, 0.25f};
    cout<<'\n'<<"kết quả thử nghiệm rmsnorm2d:"<<'\n';
    return 0;
}