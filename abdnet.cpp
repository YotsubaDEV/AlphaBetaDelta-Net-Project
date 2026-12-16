#include <vector>
#include <mdspan>
#include <print>
#include <cmath>
#include <numeric>
#include <execution>
#include <algorithm>
#include <span>
#include <string>
#include <fstream>
#include <cstdint>
#include <unordered_map>
constexpr double base = 10000.0;
constexpr int max_seq_len = 5120;
constexpr int d_model = 768;
constexpr int n_heads = 16;
constexpr int expand = 4;
constexpr int d_heads = d_model / n_heads;
constexpr int d_ff = d_model*expand;
constexpr size_t kernel_size = 4;
constexpr size_t n_layers=12;
using Ten4D=std::mdspan<float, std::dextents<size_t, 4>>;
using constTen4D=std::mdspan<const float, std::dextents<size_t, 4>>;
using Ten3D=std::mdspan<float, std::dextents<size_t, 3>>;
using constTen3D=std::mdspan<const float, std::dextents<size_t, 3>>;
using Mat2D=std::mdspan<float, std::dextents<size_t, 2>>;
using constMat2D=std::mdspan<const float, std::dextents<size_t, 2>>;
using Vec1D=std::mdspan<float, std::dextents<size_t, 1>>;
using constVec1D=std::mdspan<const float, std::dextents<size_t, 1>>;
struct AttnWeights{constMat2D w_att, A_q, A_k, A_v, B_q, B_k, B_v, wconv_Q, wconv_K, wconv_V, b_abd, Alog, w_o;constVec1D S_q, S_k, S_v, bias_q, bias_k, bias_v, bconv_q, bconv_k, bconv_v, w_norm,Q_norm;constTen3D w_abd,w_delta;};
struct FFNWeight{constMat2D w_up,w_gate,w_down;constVec1D w_norm;};
struct AttnCache{Mat2D x_add, Q, K, V, yA, yB, yW, conv_state_Q, conv_state_K, conv_state_V, conved_Q, conved_K, conved_V, ABD, Za, Zb, Zd,Delta,Alpha,Beta,KV,merge_Head,Out;Vec1D V_old, Delta_V;Ten3D ssm_state, Q_hs, K_hs, V_hs,out_core;};
struct FFNCache{Mat2D out,gate,y;};
struct All_layers_weight{constTen3D w_att, A_q, A_k, A_v, B_q, B_k, B_v, wconv_Q, wconv_K, wconv_V, b_abd, Alog, w_o,w_up,w_gate,w_down;constMat2D S_q, S_k, S_v, bias_q, bias_k, bias_v, bconv_q, bconv_k, bconv_v, w_normattn,Q_norm,w_normffn;constTen4D w_abd,w_delta;};
struct All_layers_state{Ten4D State;Ten3D conv_state_Q, conv_state_K, conv_state_V;};
void rmsnorm1d(Vec1D x, constVec1D w, float eps=1e-5f){
    double dim=static_cast<double>(x.size());
    double inv_rms=0;
    if(x.is_exhaustive()){
        inv_rms=std::transform_reduce(
            std::execution::unseq,
            x.data_handle(),x.data_handle() + x.size(),
            0.0,
            std::plus<>{},
            [](float xi) { return static_cast<double>(xi) * xi;}
        );
    }
    else{
        for(size_t i=0;i<x.size();i++){
            inv_rms+=static_cast<double>(x[i]) * x[i];
        }
    }
    inv_rms=1.0/(std::sqrt(inv_rms/dim+eps));
    for(size_t i=0;i<x.size();i++){
        x[i]=x[i]*static_cast<float>(inv_rms)*w[i];
    }
}
void rmsnorm2d(Mat2D x, constVec1D w, float eps = 1e-5f){
    for(size_t t=0;t<x.extent(0);t++){
        Vec1D row(&x[t, 0], x.extent(1));
        rmsnorm1d(row, w, eps);
    }
}
void matmulVec(Vec1D y, constVec1D x, constMat2D w){
    double dot_val=0;
    for(size_t j=0;j<w.extent(0);j++){
        constVec1D row_vec(&w[j, 0], w.extent(1));
        dot_val=0;
        if(x.is_exhaustive() && row_vec.is_exhaustive()){
            dot_val=std::transform_reduce(
                std::execution::unseq,
                x.data_handle(),x.data_handle() + x.size(),
                row_vec.data_handle(),
                0.0
            );
        }
        else{
            for(size_t i=0;i<x.size();i++){
                dot_val+=static_cast<double>(x[i])*w[j,i];
            }
        }
        y[j]=static_cast<float>(dot_val);
    }
}
void matmulVecBias(Vec1D y, constVec1D x, constMat2D w, constVec1D bias){
    double dot_val=0;
    for(size_t j=0;j<w.extent(0);j++){
        constVec1D row_vec(&w[j, 0], w.extent(1));
        dot_val=0;
        if(x.is_exhaustive() && row_vec.is_exhaustive()){
            dot_val=std::transform_reduce(
                std::execution::unseq,
                x.data_handle(),x.data_handle() + x.size(),
                row_vec.data_handle(),
                0.0
            );
        }
        else{
            for(size_t i=0;i<x.size();i++){
                dot_val+=static_cast<double>(x[i])*w[j,i];
            }
        }
        y[j]=static_cast<float>(dot_val+static_cast<double>(bias[j]));
    }
}
void matmul2D(Mat2D y, constMat2D x, constMat2D w){
    for(size_t t=0;t<x.extent(0);t++){
        constVec1D row_x(&x[t, 0], x.extent(1));
        Vec1D row_y(&y[t, 0], y.extent(1));
        matmulVec(row_y,row_x, w);
    }
}
void matmul2DBias(Mat2D y, constMat2D x, constMat2D w, constVec1D bias){
    for(size_t t=0;t<x.extent(0);t++){
        constVec1D row_x(&x[t, 0], x.extent(1));
        Vec1D row_y(&y[t, 0], y.extent(1));
        matmulVecBias(row_y,row_x, w, bias);
    }
}
float find_max(constVec1D v){
    if(v.empty()){
        return 0.0f;
    }
    if(v.is_exhaustive()){    
        std::span<const float> search(v.data_handle(), v.size());
        return std::ranges::max(search);
    }
    else{
        float max=v[0];
        for(size_t i=1;i<v.size();i++){
            if(v[i]>max){
                max=v[i];
            }
        }
        return max;
    }
}
void softmaxVec(Vec1D y, constVec1D x){
    if(x.empty()){
        return;
    }
    float max_val=find_max(x);
    for(size_t i=0;i<x.extent(0);i++){
        y[i]=std::exp(x[i]-max_val);
    }
    double sum_softmax=0;
    if(y.is_exhaustive()){
        sum_softmax=std::transform_reduce(
            std::execution::unseq,
            y.data_handle(),y.data_handle() + y.size(),
            0.0,
            std::plus<>{},
            [](float yi) { return static_cast<double>(yi);}
        );
    }
    else{
        for(size_t i=0;i<x.size();i++){
            sum_softmax+=y[i];
        }
    }
    sum_softmax=1.0/sum_softmax;
    for(size_t i=0;i<x.extent(0);i++){
        y[i]*=static_cast<float>(sum_softmax);
    }
}
void softmaxMat(Mat2D y, constMat2D x){
    if(x.empty()){
        return;
    }
    for(size_t t=0;t<x.extent(0);t++){
        constVec1D row_x(&x[t, 0], x.extent(1));
        Vec1D row_y(&y[t, 0], y.extent(1));
        softmaxVec(row_y,row_x);
    }
}
void SiLU(const float& x, float& y){
    double x_val=static_cast<double>(x);
    y=static_cast<float>(x_val/(1+std::exp(-x_val)));
}
void sigmoid(const float& x, float& y){
    double x_val=static_cast<double>(x);
    y=static_cast<float>(1.0/(1+std::exp(-x_val)));
}
void l_2Vec(Vec1D y, constVec1D x, float eps=1e-5f){
    double sum_sq=0;
    if(x.is_exhaustive()){
        sum_sq=std::transform_reduce(
            std::execution::unseq,
            x.data_handle(),x.data_handle() + x.size(),
            0.0,
            std::plus<>{},
            [](float xi) { return static_cast<double>(xi) * xi;}
        );
    }
    else{
        for(size_t i=0;i<x.extent(0);i++){
            sum_sq+=static_cast<double>(x[i])*x[i];
        }
    }
    float scale_l2=static_cast<float>(1.0/std::sqrt(sum_sq+eps));
    for(size_t i=0;i<x.extent(0);i++){
        y[i]=x[i]*scale_l2;
    }
}
void l_2Mat(Mat2D y, constMat2D x, float eps=1e-5f){
    for(size_t t=0;t<x.extent(0);t++){
        constVec1D x_row(&x[t, 0], x.extent(1));
        Vec1D y_row(&y[t, 0], y.extent(1));
        l_2Vec(y_row,x_row,eps);
    }
}
void softplus(const float& x,float& y){
    if(x>20.0f){y=x;}
    else if(x<-20.0f){y=0.0f;}
    else{y=std::log1pf(std::exp(x));}
}
void OuterProduct(Mat2D y, constVec1D u, constVec1D v){
    for(size_t i=0;i<u.size();i++){
        for(size_t j=0;j<v.size();j++){
            y[i, j]=static_cast<float>(static_cast<double>(u[i])*v[j]);
        }
    }
}
void conv1d(Mat2D y, Mat2D conv_state, constMat2D x, constMat2D w, constVec1D bias, const size_t& d_conv){
    size_t d_conv_state=d_conv-1;
    for(size_t t=0;t<x.extent(0);t++){
        for(size_t i=0;i<x.extent(1);i++){
            y[t,i]=bias[i];
        }
    }
    for(size_t t=0;t<x.extent(0);t++){
        for(size_t k=0;k<d_conv;k++){
            for(size_t i=0;i<x.extent(1);i++){
                if(t+k<d_conv_state){
                    y[t,i]+=conv_state[t+k,i]*w[i,k];
                }
                else{
                    y[t,i]+=x[t+k-d_conv_state,i]*w[i,k];
                }
            }
        }
    }
    for(size_t t=0;t<conv_state.extent(0);t++){
        for(size_t i=0;i<conv_state.extent(1);i++){
            if(t+x.extent(0)<d_conv_state){
                conv_state[t,i]=conv_state[t+x.extent(0),i];
            }
            else{
                conv_state[t,i]=x[t+x.extent(0)-d_conv_state,i];
            }
        }
    }
}
void init_cos_sin_table(Mat2D sin_table,Mat2D cos_table){
    double freq;
    for(size_t j=0;j<d_heads/2;j++){
        freq=1.0/std::pow(base,2*j/static_cast<double>(d_heads));
        for(size_t t=0;t<max_seq_len;t++){
            sin_table[t,j]=static_cast<float>(std::sin(freq*t));
            cos_table[t,j]=static_cast<float>(std::cos(freq*t));
        }
    }
}
void RoPE(Mat2D y, constMat2D x, constMat2D cos_table, constMat2D sin_table,size_t start_pos){
    float x_val;
    float y_val;
    size_t half=x.extent(1)/2;
    for(size_t t=0;t<x.extent(0);t++){
        for(size_t i=0;i<half;i++){
            x_val=x[t,i];
            y_val=x[t,i+half];
            y[t,i]=x_val*cos_table[t+start_pos,i]-y_val*sin_table[t+start_pos,i];
            y[t,i+half]=x_val*sin_table[t+start_pos,i]+y_val*cos_table[t+start_pos,i];
        }
    }
}
void gateSwiGLUFull(Mat2D y, constMat2D x, constMat2D w_gate, constMat2D w_up,Mat2D gate){
    float silu_y;
    matmul2D(gate,x,w_gate);
    matmul2D(y,x,w_up);
    for(size_t t=0;t<y.extent(0);t++){
        for(size_t i=0;i<y.extent(1);i++){
            SiLU(gate[t,i],silu_y);
            y[t,i]*=silu_y;
        }
    }
}
void outSwiGLU(Mat2D y, constMat2D x, constMat2D w_down){
    matmul2D(y,x,w_down);
}
void linear_lora(Mat2D y,Mat2D yA,Mat2D yB,Mat2D yW, constMat2D x, constMat2D w, constMat2D A, constMat2D B, constVec1D S, constVec1D bias){
    matmul2D(yW,x,w);
    matmul2D(yA,x,A);
    matmul2DBias(yB,yA,B,bias);
    for(size_t t=0;t<yW.extent(0);t++){
        for(size_t i=0;i<yW.extent(1);i++){
            y[t,i]=yW[t,i]*S[i]+yB[t,i];
        }
    }
}
void splitHead(Ten3D y, constMat2D x){
    for(size_t t=0;t<x.extent(0);t++){
        for(size_t h=0;h<n_heads;h++){
            for(size_t i=0;i<d_heads;i++){
                y[h,t,i]=x[t,i+h*d_heads];
            }
        }
    }
}
void ABDNET_Core(Mat2D x,Ten3D Q,Ten3D K, Ten3D V,const AttnWeights& w,AttnCache& cache){
    float y;
    float z;
    for(size_t h=0;h<n_heads;h++){
        Mat2D Matssm(&cache.ssm_state[h,0, 0], cache.ssm_state.extent(1),cache.ssm_state.extent(2));
        Mat2D MatY(&cache.out_core[h,0, 0], cache.out_core.extent(1),cache.out_core.extent(2));

        constMat2D MatWDelta(&w.w_delta[h,0, 0], w.w_delta.extent(1),w.w_delta.extent(2));
        constMat2D MatWabd(&w.w_abd[h,0, 0], w.w_abd.extent(1),w.w_abd.extent(2));
        constVec1D Bias_row(&w.b_abd[h,0],w.b_abd.extent(1));
        constVec1D Alog_row(&w.Alog[h,0],w.Alog.extent(1));

        Mat2D MatK(&K[h,0, 0], K.extent(1),K.extent(2));
        Mat2D MatV(&V[h,0, 0], V.extent(1),V.extent(2));
        Mat2D MatQ(&Q[h,0, 0], Q.extent(1),Q.extent(2));
        matmul2DBias(cache.ABD,x,MatWabd,Bias_row);
        for(size_t t=0;t<cache.ABD.extent(0);t++){
            for(size_t i=0;i<d_heads;i++){
                cache.Za[t,i]=cache.ABD[t,i];
                cache.Zb[t,i]=cache.ABD[t,i+d_heads];
                cache.Zd[t,i]=cache.ABD[t,i+2*d_heads];
            }
        }
        for(size_t t=0;t<cache.Za.extent(0);t++){
            Vec1D A_row(&cache.Za[t,0],cache.Za.extent(1));
            Vec1D B_row(&cache.Zb[t,0],cache.Zb.extent(1));
            Vec1D D_row(&cache.Zd[t,0],cache.Zd.extent(1));

            Vec1D Delta_row(&cache.Delta[t,0],cache.Delta.extent(1));
            Vec1D Alpha_row(&cache.Alpha[t,0],cache.Alpha.extent(1));
            Vec1D Beta_row(&cache.Beta[t,0],cache.Beta.extent(1));

            Vec1D Ktok(&MatK[t,0],MatK.extent(1));
            Vec1D Vtok(&MatV[t,0],MatV.extent(1));
            Vec1D Qtok(&MatQ[t,0],MatQ.extent(1));

            Vec1D Y_row(&MatY[t,0],MatY.extent(1));
            matmulVecBias(Delta_row,D_row,MatWDelta,A_row);
            for(size_t i=0;i<Delta_row.size();i++){
                softplus(Delta_row[i],y);
                Delta_row[i]=y;
                Alpha_row[i]=std::exp(-std::exp(Alog_row[i])*y);
                sigmoid(B_row[i],y);
                softplus(A_row[i],z);
                Beta_row[i]=y*z;
            }
            matmulVec(cache.V_old,Ktok,Matssm);
            for(size_t i=0;i<cache.V_old.size();i++){
                cache.Delta_V[i]=Vtok[i]-cache.V_old[i];
            }
            OuterProduct(cache.KV,cache.Delta_V,Ktok);
            for(size_t j=0;j<Matssm.extent(0);j++){
                for(size_t i=0;i<Matssm.extent(1);i++){
                    Matssm[j,i]=Alpha_row[i]*Matssm[j,i]+Beta_row[i]*cache.KV[j,i];
                }
            }
            matmulVec(Y_row,Qtok,Matssm);
        }
    }
}
void mergeHead(AttnCache& cache){
    for(size_t t=0;t<cache.out_core.extent(1);t++){
        for(size_t h=0;h<cache.out_core.extent(0);h++){
            for(size_t i=0;i<cache.out_core.extent(2);i++){
                cache.merge_Head[t,i+h*d_heads]=cache.out_core[h,t,i];
            }
        }
    }
}
void attention(Mat2D x,const AttnWeights& w,AttnCache& cache,size_t start_pos, constMat2D cos_table, constMat2D sin_table){
    float y;
    for(size_t t=0;t<x.extent(0);t++){
        for(size_t i=0;i<x.extent(1);i++){
            cache.x_add[t,i]=x[t,i];
        }
    }
    rmsnorm2d(x,w.w_norm);
    linear_lora(cache.Q,cache.yA,cache.yB,cache.yW,x,w.w_att,w.A_q,w.B_q,w.S_q,w.bias_q);
    linear_lora(cache.K,cache.yA,cache.yB,cache.yW,x,w.w_att,w.A_k,w.B_k,w.S_k,w.bias_k);
    linear_lora(cache.V,cache.yA,cache.yB,cache.yW,x,w.w_att,w.A_v,w.B_v,w.S_v,w.bias_v);
    conv1d(cache.conved_Q,cache.conv_state_Q,cache.Q,w.wconv_Q,w.bconv_q,kernel_size);
    conv1d(cache.conved_K,cache.conv_state_K,cache.K,w.wconv_K,w.bconv_k,kernel_size);
    conv1d(cache.conved_V,cache.conv_state_V,cache.V,w.wconv_V,w.bconv_v,kernel_size);
    for(size_t t=0;t<cache.conved_Q.extent(0);t++){
        for(size_t i=0;i<cache.conved_Q.extent(1);i++){
            SiLU(cache.conved_Q[t,i],y);
            cache.conved_Q[t,i]=y;
            SiLU(cache.conved_K[t,i],y);
            cache.conved_K[t,i]=y;
            SiLU(cache.conved_V[t,i],y);
            cache.conved_V[t,i]=y;
        }
    }
    splitHead(cache.Q_hs,cache.conved_Q);
    splitHead(cache.K_hs,cache.conved_K);
    splitHead(cache.V_hs,cache.conved_V);
    for(size_t h=0;h<n_heads;h++){
        Mat2D MatQ(&cache.Q_hs[h,0, 0], cache.Q_hs.extent(1),cache.Q_hs.extent(2));
        Mat2D MatK(&cache.K_hs[h,0, 0], cache.K_hs.extent(1),cache.K_hs.extent(2));
        rmsnorm2d(MatQ,w.Q_norm);
        l_2Mat(MatK,MatK);
        RoPE(MatQ,MatQ,cos_table,sin_table,start_pos);
        RoPE(MatK,MatK,cos_table,sin_table,start_pos);
    }
    ABDNET_Core(x,cache.Q_hs,cache.K_hs,cache.V_hs,w,cache);
    mergeHead(cache);
    for(size_t t=0;t<cache.merge_Head.extent(0);t++){
        Vec1D row_in(&cache.merge_Head[t,0], cache.merge_Head.extent(1));
        Vec1D row_out(&cache.Out[t,0], cache.Out.extent(1));
        Vec1D row_xadd(&cache.x_add[t,0], cache.x_add.extent(1));
        matmulVecBias(row_out,row_in,w.w_o,row_xadd);
    }
}
void SwiGLU(Mat2D x,const FFNWeight& w,AttnCache& cacheattn,FFNCache& cacheffn){
    for(size_t t=0;t<cacheattn.Out.extent(0);t++){
        for(size_t i=0;i<cacheattn.Out.extent(1);i++){
            cacheattn.x_add[t,i]=cacheattn.Out[t,i];
        }
    }
    rmsnorm2d(cacheattn.Out,w.w_norm);
    gateSwiGLUFull(cacheffn.out,cacheattn.Out,w.w_gate,w.w_up,cacheffn.gate);
    outSwiGLU(cacheffn.y,cacheffn.out,w.w_down);
    for(size_t t=0;t<cacheffn.y.extent(0);t++){
        for(size_t i=0;i<cacheffn.y.extent(1);i++){
            x[t,i]=cacheffn.y[t,i]+cacheattn.x_add[t,i];
        }
    }
}
void ABDNet_Block(Mat2D x,const AttnWeights& wattn,AttnCache& cacheattn,size_t start_pos, constMat2D cos_table, constMat2D sin_table,const FFNWeight& wffn,FFNCache& cacheffn){
    attention(x,wattn,cacheattn,start_pos,cos_table,sin_table);
    SwiGLU(x,wffn,cacheattn,cacheffn);
}
void Full_layer(Mat2D x,const All_layers_state& state,All_layers_weight& w, AttnCache& cacheattn,size_t start_pos, constMat2D cos_table, constMat2D sin_table,FFNCache& cacheffn){
    for(size_t l=0;l<n_layers;l++){
        AttnWeights w_att{.w_att=constMat2D(&w.w_att[l, 0, 0], w.w_att.extent(1), w.w_att.extent(2)), 
            .A_q=constMat2D(&w.A_q[l, 0, 0], w.A_q.extent(1), w.A_q.extent(2)), 
            .A_k=constMat2D(&w.A_k[l, 0, 0], w.A_k.extent(1), w.A_k.extent(2)), 
            .A_v=constMat2D(&w.A_v[l, 0, 0], w.A_v.extent(1), w.A_v.extent(2)), 
            .B_q=constMat2D(&w.B_q[l, 0, 0], w.B_q.extent(1), w.B_q.extent(2)), 
            .B_k=constMat2D(&w.B_k[l, 0, 0], w.B_k.extent(1), w.B_k.extent(2)), 
            .B_v=constMat2D(&w.B_v[l, 0, 0], w.B_v.extent(1), w.B_v.extent(2)), 
            .wconv_Q=constMat2D(&w.wconv_Q[l, 0, 0], w.wconv_Q.extent(1), w.wconv_Q.extent(2)), 
            .wconv_K=constMat2D(&w.wconv_K[l, 0, 0], w.wconv_K.extent(1), w.wconv_K.extent(2)), 
            .wconv_V=constMat2D(&w.wconv_V[l, 0, 0], w.wconv_V.extent(1), w.wconv_V.extent(2)), 
            .b_abd=constMat2D(&w.b_abd[l, 0, 0], w.b_abd.extent(1), w.b_abd.extent(2)), 
            .Alog=constMat2D(&w.Alog[l, 0, 0], w.Alog.extent(1), w.Alog.extent(2)), 
            .w_o=constMat2D(&w.w_o[l, 0, 0], w.w_o.extent(1), w.w_o.extent(2)), 
            .S_q=constVec1D(&w.S_q[l,0],w.S_q.extent(1)), 
            .S_k=constVec1D(&w.S_k[l,0],w.S_k.extent(1)), 
            .S_v=constVec1D(&w.S_v[l,0],w.S_v.extent(1)), 
            .bias_q=constVec1D(&w.bias_q[l,0],w.bias_q.extent(1)), 
            .bias_k=constVec1D(&w.bias_k[l,0],w.bias_k.extent(1)), 
            .bias_v=constVec1D(&w.bias_v[l,0],w.bias_v.extent(1)), 
            .bconv_q=constVec1D(&w.bconv_q[l,0],w.bconv_q.extent(1)), 
            .bconv_k=constVec1D(&w.bconv_k[l,0],w.bconv_k.extent(1)), 
            .bconv_v=constVec1D(&w.bconv_v[l,0],w.bconv_v.extent(1)), 
            .w_norm=constVec1D(&w.w_normattn[l,0],w.w_normattn.extent(1)),
            .Q_norm=constVec1D(&w.Q_norm[l,0],w.Q_norm.extent(1)),
            .w_abd=constTen3D(&w.w_abd[l, 0, 0, 0], w.w_abd.extent(1), w.w_abd.extent(2),w.w_abd.extent(3)),
            .w_delta=constTen3D(&w.w_delta[l, 0, 0, 0], w.w_delta.extent(1), w.w_delta.extent(2),w.w_delta.extent(3))
        };
        FFNWeight w_ffn{
            .w_up=constMat2D(&w.w_up[l, 0, 0], w.w_up.extent(1), w.w_up.extent(2)), 
            .w_gate=constMat2D(&w.w_gate[l, 0, 0], w.w_gate.extent(1), w.w_gate.extent(2)), 
            .w_down=constMat2D(&w.w_down[l, 0, 0], w.w_down.extent(1), w.w_down.extent(2)), 
            .w_norm=constVec1D(&w.w_normffn[l,0],w.w_normffn.extent(1)), 
        };
        cacheattn.conv_state_K=Mat2D(&state.conv_state_K[l, 0, 0], state.conv_state_K.extent(1), state.conv_state_K.extent(2));
        cacheattn.conv_state_Q=Mat2D(&state.conv_state_Q[l, 0, 0], state.conv_state_Q.extent(1), state.conv_state_Q.extent(2)); 
        cacheattn.conv_state_V=Mat2D(&state.conv_state_V[l, 0, 0], state.conv_state_V.extent(1), state.conv_state_V.extent(2));
        cacheattn.ssm_state=Ten3D(&state.State[l, 0, 0,0], state.State.extent(1), state.State.extent(2), state.State.extent(3));
        ABDNet_Block(x,w_att,cacheattn,start_pos,cos_table,sin_table,w_ffn,cacheffn);
    }
}
void Model(std::string& text_in, std::string& text_out){
    //
}
int main(){
    std::ifstream f("vocab.bin", std::ios::binary);
    uint32_t vocab_size = 0;
    f.read(reinterpret_cast<char*>(&vocab_size), 4);
    std::vector<std::string> id_to_token(vocab_size);
    std::unordered_map<std::string, int> token_to_id;
    for (uint32_t id = 0; id < vocab_size; id++) {
        uint32_t len = 0;f.read(reinterpret_cast<char*>(&len), 4);
        std::string s(len, '\0');
        f.read(s.data(), len);
        id_to_token[id] = s;
        token_to_id[s] = static_cast<int>(id);
    }

    float x_val=0.5f;
    float y_val=0.0f;
    std::vector<float> w_buf={1.0f, 1.0f, 1.0f, 1.0f};
    Vec1D w(w_buf.data(), w_buf.size());
    std::vector<float> x_1d={2.0f, 4.2f, 1.4f, 1.67f};
    Vec1D x1d(x_1d.data(), x_1d.size());
    std::vector<float> x_2d={
        1.0f, 2.0f, 3.0f, 4.0f,
        5.0f, 6.0f, 7.0f, 8.0f
    };
    Mat2D x2d(x_2d.data(), 2, 4);
    rmsnorm1d(x1d,w);
    rmsnorm2d(x2d,w);
    std::println("ket qua rmsnorm 1d:\n[ {:.4f}, {:.4f}, {:.4f}, {:.4f} ]", x1d[0], x1d[1], x1d[2], x1d[3]);
    std::println("\nket qua rmsnorm 2d:");
    std::println("[[ {:.4f}, {:.4f}, {:.4f}, {:.4f} ], ", x2d[0,0], x2d[0,1], x2d[0,2], x2d[0,3]);
    std::println(" [ {:.4f}, {:.4f}, {:.4f}, {:.4f} ]]", x2d[1,0], x2d[1,1], x2d[1,2], x2d[1,3]);
    std::vector<float>().swap(x_1d);
    std::vector<float>().swap(x_2d);
    std::vector<float>().swap(w_buf);
    std::vector<float> x_vec_buf={1.0f, 2.0f, 1.5f, 0.15f};
    std::vector<float> bias_buf={0.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> x_mat_buf={
        1.0f, 2.0f, 1.5f, 0.15f,
        0.0f, 1.0f, 0.5f, 0.15f
    };
    std::vector<float> weight_mat_buf={
        1.0f, 2.0f, 1.5f, 0.15f,
        0.0f, 1.0f, 0.5f, 0.15f,
        1.0f, 2.0f, 1.5f, 0.15f,
        0.0f, 1.0f, 0.5f, 0.15f,
    };
    std::vector<float> y_vec_buf(4, 0.0f);
    std::vector<float> yb_vec_buf(4, 0.0f);
    std::vector<float> y_mat_buf(8, 0.0f);
    std::vector<float> yb_mat_buf(8, 0.0f);
    Vec1D x_vec(x_vec_buf.data(), x_vec_buf.size());
    Vec1D bias(bias_buf.data(), bias_buf.size());
    Mat2D x_mat(x_mat_buf.data(), 2, 4);
    Mat2D weight_mat(weight_mat_buf.data(), 4, 4);
    Vec1D y_vec(y_vec_buf.data(), y_vec_buf.size());
    Vec1D yb_vec(yb_vec_buf.data(), yb_vec_buf.size());
    Mat2D y_mat(y_mat_buf.data(), 2, 4);
    Mat2D yb_mat(yb_mat_buf.data(), 2, 4);
    matmulVec(y_vec, x_vec, weight_mat);

    std::println("\nket qua nhan ma tran cua vector x@w:");
    std::println("[ {:.4f}, {:.4f}, {:.4f}, {:.4f} ]", y_vec[0],y_vec[1],y_vec[2],y_vec[3]);

    matmulVecBias(yb_vec, x_vec, weight_mat,bias);
    std::println("\nket qua nhan ma tran cua vector x@w+b:");
    std::println("[ {:.4f}, {:.4f}, {:.4f}, {:.4f} ]", yb_vec[0],yb_vec[1],yb_vec[2],yb_vec[3]);

    std::println("\nket qua nhan ma tran x@w:");
    matmul2D(y_mat, x_mat, weight_mat);
    std::println("[[ {:.4f}, {:.4f}, {:.4f}, {:.4f} ],", y_mat[0,0],y_mat[0,1],y_mat[0,2],y_mat[0,3]);
    std::println(" [ {:.4f}, {:.4f}, {:.4f}, {:.4f} ]]", y_mat[1,0],y_mat[1,1],y_mat[1,2],y_mat[1,3]);

    std::println("\nket qua nhan ma tran x@w+b:");
    matmul2DBias(yb_mat, x_mat, weight_mat,bias);
    std::println("[[ {:.4f}, {:.4f}, {:.4f}, {:.4f} ],", yb_mat[0,0],yb_mat[0,1],yb_mat[0,2],yb_mat[0,3]);
    std::println(" [ {:.4f}, {:.4f}, {:.4f}, {:.4f} ]]", yb_mat[1,0],yb_mat[1,1],yb_mat[1,2],yb_mat[1,3]);

    std::println("\nket qua softmax cua Vector:");
    softmaxVec(y_vec,x_vec);
    std::println("[ {:.4f}, {:.4f}, {:.4f}, {:.4f} ]", y_vec[0],y_vec[1],y_vec[2],y_vec[3]);

    std::println("\nket qua softmax cua ma tran:");
    softmaxMat(y_mat,x_mat);
    std::println("[[ {:.4f}, {:.4f}, {:.4f}, {:.4f} ],", y_mat[0,0],y_mat[0,1],y_mat[0,2],y_mat[0,3]);
    std::println(" [ {:.4f}, {:.4f}, {:.4f}, {:.4f} ]]", y_mat[1,0],y_mat[1,1],y_mat[1,2],y_mat[1,3]);

    SiLU(x_val,y_val);
    std::println("\nket qua SiLU cua x: {:.4f}",y_val);

    l_2Vec(y_vec,x_vec);
    std::println("\nket qua cua ham L2 caa vec x:");
    std::println("[ {:.4f}, {:.4f}, {:.4f}, {:.4f} ]", y_vec[0],y_vec[1],y_vec[2],y_vec[3]);

    std::println("\nket qua cua ham L2 cua matrix x:");
    l_2Mat(y_mat,x_mat);
    std::println("[[ {:.4f}, {:.4f}, {:.4f}, {:.4f} ],", y_mat[0,0],y_mat[0,1],y_mat[0,2],y_mat[0,3]);
    std::println(" [ {:.4f}, {:.4f}, {:.4f}, {:.4f} ]]", y_mat[1,0],y_mat[1,1],y_mat[1,2],y_mat[1,3]);

    softplus(x_val,y_val);
    std::println("\nket qua softplus cua x: {:.4f}",y_val);

    std::vector<float> u_buf={0.34f, 0.76f, 0.16f, 1.0f};
    Vec1D u(u_buf.data(), u_buf.size());
    std::vector<float> v_buf={1.2f, 0.0f, 0.23f, 2.0f};
    Vec1D v(v_buf.data(), v_buf.size());
    std::vector<float> y_mat_op_buf(16, 0.0f);
    Mat2D y_mat_op(y_mat_op_buf.data(), 4, 4);
    OuterProduct(y_mat_op,u,v);
    std::println("\nket qua cua ham Outer Product cua vec u:voi vec v:");
    std::println("[[ {:.4f}, {:.4f}, {:.4f}, {:.4f} ],", y_mat_op[0,0],y_mat_op[0,1],y_mat_op[0,2],y_mat_op[0,3]);
    std::println(" [ {:.4f}, {:.4f}, {:.4f}, {:.4f} ],", y_mat_op[1,0],y_mat_op[1,1],y_mat_op[1,2],y_mat_op[1,3]);
    std::println(" [ {:.4f}, {:.4f}, {:.4f}, {:.4f} ],", y_mat_op[2,0],y_mat_op[2,1],y_mat_op[2,2],y_mat_op[2,3]);
    std::println(" [ {:.4f}, {:.4f}, {:.4f}, {:.4f} ]]", y_mat_op[3,0],y_mat_op[3,1],y_mat_op[3,2],y_mat_op[3,3]);

    std::vector<float> conv_state_buf(6, 0.0f);
    Mat2D conv_state(conv_state_buf.data(), 3, 2);
    std::vector<float> y_conv1d_buf(4, 0.0f);
    Mat2D y_conv1d(y_conv1d_buf.data(), 2, 2);
    std::vector<float> wconv1d_mat_buf={
        1.0f, 2.0f, 1.5f, 0.15f,
        0.0f, 1.0f, 0.5f, 0.15f,
    };
    Mat2D wconv1d_mat(wconv1d_mat_buf.data(), 2, 4);
    std::vector<float> xconv1d_mat_buf={
        1.5f, 0.15f,
        0.0f, 1.0f,
    };
    Mat2D xconv1d_mat(xconv1d_mat_buf.data(), 2, 2);
    std::vector<float> biasconv_buf={0.0f, 0.0f};
    Vec1D biasconv(biasconv_buf.data(), biasconv_buf.size());
    conv1d(y_conv1d,conv_state,xconv1d_mat,wconv1d_mat,biasconv,4);

    std::println("\nket qua cua ham conv1d cua matrix x:");
    std::println("[[ {:.4f}, {:.4f} ],", y_conv1d[0,0],y_conv1d[0,1]);
    std::println(" [ {:.4f}, {:.4f} ]]", y_conv1d[1,0],y_conv1d[1,1]);

    std::println("\nconv state cua ham conv1d cua matrix x:");
    std::println("[[ {:.4f}, {:.4f} ],", conv_state[0,0],conv_state[0,1]);
    std::println(" [ {:.4f}, {:.4f} ],", conv_state[1,0],conv_state[1,1]);
    std::println(" [ {:.4f}, {:.4f} ]]", conv_state[2,0],conv_state[2,1]);

    std::println("\nket qua RoPE cua x:");
    std::vector<float> cos_table_buf(max_seq_len*d_heads/2, 0.0f);
    Mat2D cos_table(cos_table_buf.data(), max_seq_len, d_heads/2);
    std::vector<float> sin_table_buf(max_seq_len*d_heads/2, 0.0f);
    Mat2D sin_table(sin_table_buf.data(), max_seq_len, d_heads/2);
    init_cos_sin_table(sin_table,cos_table);
    RoPE(y_mat,x_mat,cos_table,sin_table,0);
    std::println("[[ {:.4f}, {:.4f}, {:.4f}, {:.4f} ],", y_mat[0,0],y_mat[0,1],y_mat[0,2],y_mat[0,3]);
    std::println(" [ {:.4f}, {:.4f}, {:.4f}, {:.4f} ]]", y_mat[1,0],y_mat[1,1],y_mat[1,2],y_mat[1,3]);
    std::println("hay chat voi ABD");
    return 0;
}