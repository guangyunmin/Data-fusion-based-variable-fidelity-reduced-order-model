clc; clear; close all;

%% ==== 参数设置 ====
sigma_HF = 0.1;
epsilon = 1e-6;
nPOD = 4;

%% ==== 加载数据 ====
load('TimCoe_HF_init150.mat');  % --> 变量：TimCoe (38×4), idx_HF (1×38)
inlet_V = 5:1:10;
inlet_T = 470:10:520;
heat_flux = (0.5:0.1:1)*1E6;

A = length(inlet_V);
B = length(inlet_T);
C = length(heat_flux);

X_all = zeros(A*B*C, 3);
idx = 1;
for i = 1:A
    for j = 1:B
        for k = 1:C
            X_all(idx, :) = [inlet_V(i), inlet_T(j), heat_flux(k)];
            idx = idx + 1;
        end
    end
end
idx_HF = 1:150;
Y_HF_all = NaN(216, nPOD);
Y_HF_all(idx_HF, :) = TimCoe(:, 1:nPOD);  % 插入38个高保真样本

% ==== 归一化输入 ====
X_min = min(X_all);
X_max = max(X_all);
X_scaled = (X_all - X_min) ./ (X_max - X_min);

% ==== 归一化输出（仅38个高保真）====
Y_min = min(TimCoe(:, 1:nPOD));
Y_max = max(TimCoe(:, 1:nPOD));
Y_range = Y_max - Y_min;
Y_HF_scaled = (Y_HF_all - Y_min) ./ Y_range;

%% ==== 单保真RBF建模（不含残差模型）====
for i = 1:nPOD
    X_HF = X_scaled(idx_HF, :);
    y_HF = Y_HF_scaled(idx_HF, i);

    % 训练RBF
    Phi_HF = exp(-pdist2(X_HF,X_HF).^2 / (2*sigma_HF^2));
    W_HF = (Phi_HF + epsilon*eye(length(idx_HF))) \ y_HF;

    % 预测
    Phi_all = exp(-pdist2(X_scaled, X_HF).^2 / (2*sigma_HF^2));
    Y_HF_pred_scaled(:, i) = Phi_all * W_HF;
end

%% ==== 反归一化 ====
Y_HF_pred = Y_HF_pred_scaled .* Y_range + Y_min;

%% ==== 可视化验证（仅在HF点上）====
fprintf('======= 验证在已知 %d 个高保真点上的预测精度 =======\n', length(idx_HF));
for i = 1:nPOD
    y_true = TimCoe(:,i);
    y_pred = Y_HF_pred(idx_HF,i);
    R2 = 1 - sum((y_true - y_pred).^2) / sum((y_true - mean(y_true)).^2);
    RMSE = sqrt(mean((y_true - y_pred).^2));
    fprintf('POD %d: R² = %.4f, RMSE = %.4e\n', i, R2, RMSE);
end


phi_Pod = phi;
PUVWT_Pod = Y_HF_pred(:, 1:nPOD) * phi_Pod(:, 1:nPOD)';  % (216 × DoF)
PUVWT_Pod = PUVWT_Pod + mean_PUVWT;

% ==== 读取真实216个HF流场 ====
i = 1;
for j = 1:216
    j
    fid = fopen("C:\Users\Gc'lou'd\OneDrive\JingdouUniversity\界面推导论文\Matlab\CFDsimulation\POD\5dHF\ex" + num2str(j) + "_chazhikuai.dat", 'r');
    puvwt = [];
    for l = 1:63327
        thead{l} = fgetl(fid);
    end
    nzone = 0;
    while ~feof(fid)
        nzone = nzone + 1;
        iz = 0;
        clear zonehead;
        while true
            temphead = fgetl(fid);
            qqstr = length(str2num(temphead));
            if qqstr > 0
                break
            end
            iz = iz + 1;
            zonehead{iz} = temphead;
        end
        allzonehead{nzone} = zonehead;
        xf5data = str2num(temphead);
        for izl = 1:length(zonehead)
            headdata = zonehead{izl};
            if headdata(1:2) == ' I'
                break
            end
        end
        qq = zonehead{izl};
        nequal = find(qq == '=');
        ndouhao = find(qq == ',');
        Nnodes = str2double(qq(nequal(1)+1:ndouhao(1)-1))^2;
        allNnodes(nzone) = Nnodes;
        xtemp = fscanf(fid,'%lf',[1,Nnodes-5]);
        x{nzone} = [xf5data, xtemp];
        y{nzone} = fscanf(fid,'%lf',[1,Nnodes]);
        z{nzone} = fscanf(fid,'%lf',[1,Nnodes]);
        p = fscanf(fid,'%lf',[1,Nnodes]);
        u = fscanf(fid,'%lf',[1,Nnodes]);
        v = fscanf(fid,'%lf',[1,Nnodes]);
        w = fscanf(fid,'%lf',[1,Nnodes]);
        t = fscanf(fid,'%lf\n',[1,Nnodes]);
        puvwt = [puvwt, p, u, v, w, t];
    end
    PUVWT_HF216(i,:) = puvwt;
    fclose(fid);
    i = i + 1;
end


%% ==== 相对误差计算 ====
epsilon = 1e-8;  % 避免除以0

% 假设 PUVWT_HF216 和 PUVWT_Pod 的维度是 (216 × DoF)，DoF = 5 × 200×200 = 5×40000
n_samples = size(PUVWT_HF216, 1);  % 216
DoF_total = size(PUVWT_HF216, 2);  % 5×40000
DoF_single = DoF_total / 5;        % 每个物理量的维度，例如 40000

% 初始化存储每个变量的误差
rel_err_PUVWT = zeros(n_samples, 5);  % 每列依次为P、U、V、W、T的平均相对误差

for i = 1:5
    idx_start = (i-1)*DoF_single + 1;
    idx_end = i*DoF_single;

    HF = PUVWT_HF216(:, idx_start:idx_end);
    Pod = PUVWT_Pod(:, idx_start:idx_end);

    rel_err = abs(HF - Pod) ./ (abs(HF) + epsilon);  % 相对误差
    rel_err_samplewise = mean(rel_err, 2);           % 每个样本的平均相对误差
    rel_err_PUVWT(:, i) = rel_err_samplewise;        % 存储
end

% 计算每个变量的总体平均相对误差
mean_rerr_PUVWT = mean(rel_err_PUVWT, 1);  % 1×5

% 打印结果
var_names = {'P', 'U', 'V', 'W', 'T'};
for i = 1:5
    fprintf('🌟 %s 的平均相对误差为：%.4f (%.2f%%)\n', var_names{i}, mean_rerr_PUVWT(i), mean_rerr_PUVWT(i) * 100);
end

mkdir('前4阶_RBF流场100个高保真');
for im=1:216 %前10个模态，可以修改数字
   
    fid4=fopen(['前4阶_RBF流场150个高保真\',num2str(im),'.dat'],'w');
    for j=1:length(thead)
        fprintf(fid4,'%s\n',thead{j});
    end
    for izone=1:nzone
        for j=1:length(allzonehead{izone})
            zonehead=allzonehead{izone};
            fprintf(fid4,'%s\n',zonehead{j});
        end

        fprintf(fid4,'%f %f %f %f %f\n',x{izone});
        fprintf(fid4,'%f %f %f %f %f\n',y{izone});
        fprintf(fid4,'%f %f %f %f %f\n',z{izone});
        fprintf(fid4,'%f %f %f %f %f\n',PUVWT_Pod(im,(5*sum(allNnodes(1:izone))-5*allNnodes(izone)+1):(5*sum(allNnodes(1:izone))-4*allNnodes(izone))));
        fprintf(fid4,'%f %f %f %f %f\n',PUVWT_Pod(im,(5*sum(allNnodes(1:izone))-4*allNnodes(izone)+1):(5*sum(allNnodes(1:izone))-3*allNnodes(izone))));
        fprintf(fid4,'%f %f %f %f %f\n',PUVWT_Pod(im,(5*sum(allNnodes(1:izone))-3*allNnodes(izone)+1):(5*sum(allNnodes(1:izone))-2*allNnodes(izone))));
        fprintf(fid4,'%f %f %f %f %f\n',PUVWT_Pod(im,(5*sum(allNnodes(1:izone))-2*allNnodes(izone)+1):(5*sum(allNnodes(1:izone))-allNnodes(izone))));
        fprintf(fid4,'%f %f %f %f %f\n',PUVWT_Pod(im,(5*sum(allNnodes(1:izone))-allNnodes(izone)+1):(5*sum(allNnodes(1:izone)))));

        
    end
    fclose(fid4);
end



mkdir('前4阶_RBF流场误差100个高保真');
for im=1:216 %前10个模态，可以修改数字
   
    fid5=fopen(['前4阶_RBF流场误差100个高保真\',num2str(im),'.dat'],'w');
    for j=1:length(thead)
        fprintf(fid5,'%s\n',thead{j});
    end
    for izone=1:nzone
        for j=1:length(allzonehead{izone})
            zonehead=allzonehead{izone};
            fprintf(fid5,'%s\n',zonehead{j});
        end

        fprintf(fid5,'%f %f %f %f %f\n',x{izone});
        fprintf(fid5,'%f %f %f %f %f\n',y{izone});
        fprintf(fid5,'%f %f %f %f %f\n',z{izone});
        fprintf(fid5,'%f %f %f %f %f\n',err(im,(5*sum(allNnodes(1:izone))-5*allNnodes(izone)+1):(5*sum(allNnodes(1:izone))-4*allNnodes(izone))));
        fprintf(fid5,'%f %f %f %f %f\n',err(im,(5*sum(allNnodes(1:izone))-4*allNnodes(izone)+1):(5*sum(allNnodes(1:izone))-3*allNnodes(izone))));
        fprintf(fid5,'%f %f %f %f %f\n',err(im,(5*sum(allNnodes(1:izone))-3*allNnodes(izone)+1):(5*sum(allNnodes(1:izone))-2*allNnodes(izone))));
        fprintf(fid5,'%f %f %f %f %f\n',err(im,(5*sum(allNnodes(1:izone))-2*allNnodes(izone)+1):(5*sum(allNnodes(1:izone))-allNnodes(izone))));
        fprintf(fid5,'%f %f %f %f %f\n',err(im,(5*sum(allNnodes(1:izone))-allNnodes(izone)+1):(5*sum(allNnodes(1:izone)))));

        
    end
    fclose(fid5);
end




fprintf('✅ 所有流场数据写入完成。\n');
