clc; clear; close all;

%% ==== Step 1: 构造输入参数表 X_all（216 × 3） ====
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

%% ==== Step 2: 使用 OLHS 从 216 个样本中选 10 个索引 ====
X_norm = normalize(X_all, 'range');  % 归一化到 [0,1]
X_olhs = lhsdesign(10, 3);           % 生成10个均匀分布点
idx_olhs = zeros(10, 1);
i=1;
for i = 1:10
    dists = vecnorm(X_norm - X_olhs(i,:), 2, 2);
    [~, idx_min] = min(dists);
    idx_olhs(i) = idx_min;
end
idx_olhs = unique(idx_olhs);  % 防止重复

fprintf('选中的10个高保真索引为：\n');
disp(idx_olhs');

%% ==== Step 3: 读取这10个高保真数据 ====
n_snapshots = length(idx_olhs);
PUVWT = [];

for i = 1:n_snapshots
    j = idx_olhs(i);
    fprintf('读取高保真样本 #%d\n', j);
    fid = fopen("C:\Users\Gc'lou'd\OneDrive\JingdouUniversity\界面推导论文\Matlab\CFDsimulation\POD\5dHF\ex" + num2str(j) + "_chazhikuai.dat", 'r');
    puvwt = [];

    for l = 1:63327
        fgetl(fid);
    end

    nzone = 0;
    while ~feof(fid)
        nzone = nzone + 1;
        iz = 0;
        clear zonehead;
        while true
            temphead = fgetl(fid);
            if length(str2num(temphead)) > 0
                break;
            end
            iz = iz + 1;
            zonehead{iz} = temphead;
        end
        xf5data = str2num(temphead);
        for izl = 1:length(zonehead)
            headdata = zonehead{izl};
            if startsWith(headdata, ' I')
                break
            end
        end
        qq = zonehead{izl};
        nequal = find(qq == '=');
        ndouhao = find(qq == ',');
        Nnodes = str2double(qq(nequal(1)+1 : ndouhao(1)-1))^2;

        xtemp = fscanf(fid,'%lf',[1,Nnodes-5]);	% x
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
    fclose(fid);
    PUVWT(i,:) = puvwt;
end

%% ==== Step 4: POD 分解 ====
mean_PUVWT = mean(PUVWT,1);
PUVWT = PUVWT - mean_PUVWT;

C = PUVWT * PUVWT' / n_snapshots;
[beta, lmd] = svd(C);
phi = PUVWT' * beta;

% 正交归一化模态基
phi = phi(:, 1:n_snapshots);         
phi = phi ./ vecnorm(phi);  
orth_test = phi(:,1:10)' * phi(:,1:10);  
disp('phi正交性测试（应接近单位阵）');
disp(orth_test);

TimCoe = PUVWT * phi;

%% ==== Step 5: 保存初始数据 ====
save('TimCoe_HF_init10.mat','TimCoe','idx_olhs','phi','mean_PUVWT');

%% ==== Step 6: 可视化POD能量 ====
k = diag(lmd);
ks = cumsum(k) / sum(k);
figure;
semilogy(1:length(k), k, 'ko-');
xlabel('模态阶数'); ylabel('log(\lambda)');
title('对数能量分布');

figure;
plot(1:length(k), ks, 'ko-');
xlabel('模态阶数'); ylabel('累计能量');
title('POD累计能量分布');
