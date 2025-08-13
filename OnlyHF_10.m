clc; clear; close all;

%% ==== 参数范围定义 ====
V_range = [5, 10];
T_range = [470, 520];
q_range = [0.5e6, 1.0e6];
param_bounds = [V_range; T_range; q_range];

%% ==== 全因子采样 ====
inlet_V = 5:1:10;
inlet_T = 470:10:520;
heat_flux = (0.5:0.1:1)*1E6;
A = length(inlet_V); B = length(inlet_T); C = length(heat_flux);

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
N_all = size(X_all, 1);

%% ==== 输入归一化 ====
X_min = min(X_all); X_max = max(X_all); X_range = X_max - X_min;
X_all_scaled = (X_all - X_min) ./ X_range;

%% ==== 只读取高保真度输出 ====
Y_HF_all = NaN(N_all, 1);
for i = 1:N_all
    try
        data_HF = importdata(sprintf("C:\\Users\\Gc'lou'd\\OneDrive\\JingdouUniversity\\变保真度\\pressuredrop_HF\\in_pressure_%d.txt", i));
        if isstruct(data_HF), data_HF = data_HF.data; end
        Y_HF_all(i) = data_HF(1);
    catch
        warning('HF样本 %d 读取失败', i);
    end
end

%% ==== 输出归一化 ====
Y_min = min(Y_HF_all, [], 'omitnan');
Y_max = max(Y_HF_all, [], 'omitnan');
Y_range = Y_max - Y_min;
Y_HF_scaled = (Y_HF_all - Y_min) ./ Y_range;

%% ==== OLHS 选择 40 个 HF 样本点 ====
N_HF_single = 100;
X_unit_single = lhsdesign(N_HF_single, 3, 'criterion', 'maximin', 'iterations', 100);
X_OLHS_single = X_unit_single .* X_range + X_min;

idx_HF_single = zeros(N_HF_single,1);
for i = 1:N_HF_single
    dists = sum((X_all - X_OLHS_single(i,:)).^2, 2);
    [~, min_idx] = min(dists);
    idx_HF_single(i) = min_idx;
end

X_HF_single = X_all_scaled(idx_HF_single, :);
Y_HF_single = Y_HF_scaled(idx_HF_single);

%% ==== 构建单保真 RBF 模型 ====
sigma_single = 10;
epsilon = 1e-6;
Phi_single = zeros(N_HF_single, N_HF_single);
for i = 1:N_HF_single
    for j = 1:N_HF_single
        r = norm(X_HF_single(i,:) - X_HF_single(j,:));
        Phi_single(i,j) = exp(-r^2 / (2*sigma_single^2));
    end
end
W_single = (Phi_single + epsilon * eye(N_HF_single)) \ Y_HF_single;

%% ==== 预测所有 216 个点 ====
Phi_single_all = zeros(N_all, N_HF_single);
for i = 1:N_all
    for j = 1:N_HF_single
        r = norm(X_all_scaled(i,:) - X_HF_single(j,:));
        Phi_single_all(i,j) = exp(-r^2 / (2*sigma_single^2));
    end
end
Y_HF_pred_single_scaled = Phi_single_all * W_single;
Y_HF_pred_single = Y_HF_pred_single_scaled * Y_range + Y_min;

%% ==== 精度指标 ====
valid_idx = ~isnan(Y_HF_all) & ~isnan(Y_HF_pred_single);
RMSE_single = sqrt(mean((Y_HF_pred_single(valid_idx) - Y_HF_all(valid_idx)).^2));
R2_single = 1 - sum((Y_HF_all(valid_idx) - Y_HF_pred_single(valid_idx)).^2) / ...
                 sum((Y_HF_all(valid_idx) - mean(Y_HF_all(valid_idx))).^2);

fprintf('\n[单保真 RBF 模型 - OLHS选点]:\n');
fprintf('  RMSE = %.4f\n', RMSE_single);
fprintf('  R²   = %.4f\n', R2_single);

%% ==== 可视化：散点图 ====
figure;
plot(Y_HF_all, Y_HF_pred_single, 'g.'); hold on;
plot(Y_HF_all, Y_HF_all, 'r--');
xlabel('True HF'); ylabel('Predicted HF');
title('单保真 RBF 预测对比');
axis equal; grid on;



%% ==== 可视化：固定 T（单位 kPa，ΔP） ====
T_list = unique(X_all(:,2));
T_fixed_values = [T_list(1), T_list(round(end/2)), T_list(end)];
V_vals = unique(X_all(:,1)); q_vals = unique(X_all(:,3));
A = length(V_vals); C = length(q_vals);

for plot_id = 1:3
    T_fixed = T_fixed_values(plot_id);
    idx_layer = abs(X_all(:,2) - T_fixed) < 1e-6;

    V_layer = X_all(idx_layer,1);
    q_layer = X_all(idx_layer,3);
    Z_true = Y_HF_all(idx_layer) / 1e3;
    Z_pred = Y_HF_pred_single(idx_layer) / 1e3;

    V_grid      = reshape(V_layer, [C, A]);
    q_grid      = reshape(q_layer/1e6, [C, A]);
    Z_true_grid = reshape(Z_true, [C, A]);
    z0 = min(Z_true_grid(:));

    R2 = 1 - sum((Z_true - Z_pred).^2) / sum((Z_true - mean(Z_true)).^2);

    figure;
    surf(V_grid, q_grid,    Z_true_grid, 'EdgeColor','none'); hold on;
    scatter3(V_layer, q_layer/1e6, Z_pred, 60, 'ro', 'filled');
    surf(V_grid, q_grid, z0*ones(size(Z_true_grid)), Z_true_grid, ...
         'FaceAlpha',0.8, 'EdgeColor','none');

    xlabel('\it<W>\rm, m/s', 'Interpreter','tex', 'FontName','Times New Roman', 'FontSize',14);
    ylabel('\it<Q>\rm, MW',  'Interpreter','tex', 'FontName','Times New Roman', 'FontSize',14);
    zlabel('\it\DeltaP\rm, kPa','Interpreter','tex','FontName','Times New Roman','FontSize',14);

    title(sprintf('\\it<T>\\rm = %.0f K, R^{2}=%.2f', T_fixed, R2), ...
        'Interpreter','tex','FontName','Times New Roman','FontSize',14);

    % 渲染
    shading interp; colormap jet;

    % 只调用一次 colorbar 并设置字体
    hcb = colorbar;
    set(hcb, 'FontName','Times New Roman', 'FontSize',13);
    % 坐标轴和刻度
    ax = gca;
    ax.LineWidth = 2;
    ax.FontName  = 'Times New Roman';
    ax.FontSize  = 13;

    xlim([5 10]);         % V 从 5 到 10 m/s
    ylim([0.5, 1.0]);      % q 从 0.5 到 1.0 MW/m²
    xticks(5:1:10);
    yticks(0.5:0.1:1.0);
    % 渲染
    shading interp; colormap jet;
    view(230,30); grid on;
end



%% ==== 可视化：固定 q（单位 kPa，ΔP） ====
q_list = unique(X_all(:,3));
q_fixed_values = [q_list(1), q_list(round(end/2)), q_list(end)];
V_vals = unique(X_all(:,1)); T_vals = unique(X_all(:,2));
A = length(V_vals); B = length(T_vals);

for plot_id = 1:3
    q_fixed = q_fixed_values(plot_id);
    idx_layer = abs(X_all(:,3) - q_fixed) < 1e-6;

    V_layer = X_all(idx_layer,1);
    T_layer = X_all(idx_layer,2);
    Z_true = Y_HF_all(idx_layer) / 1e3;      % 转 kPa
    Z_pred = Y_HF_pred_single(idx_layer) / 1e3;

    V_grid      = reshape(V_layer, [B, A]);
    T_grid      = reshape(T_layer, [B, A]);
    Z_true_grid = reshape(Z_true, [B, A]);
    z0 = min(Z_true_grid(:));

    R2 = 1 - sum((Z_true - Z_pred).^2) / sum((Z_true - mean(Z_true)).^2);

    figure;
    surf(V_grid, T_grid,     Z_true_grid, 'EdgeColor','none'); hold on;
    scatter3(V_layer, T_layer, Z_pred,     60, 'ro', 'filled');
    surf(V_grid, T_grid, z0*ones(size(Z_true_grid)), Z_true_grid, ...
         'FaceAlpha',0.8, 'EdgeColor','none');

    xlabel('\it<W>\rm, m/s',       'Interpreter','tex', 'FontName','Times New Roman', 'FontSize',14);
    ylabel('\it<T>\rm, K',         'Interpreter','tex', 'FontName','Times New Roman', 'FontSize',14);
    zlabel('\it\DeltaP\rm, kPa', 'Interpreter','tex', 'FontName','Times New Roman', 'FontSize',14);

    title(sprintf('\\it<Q>\\rm = %.2f MW/m^2, R^{2}=%.2f', q_fixed/1e6, R2), ...
        'Interpreter','tex', 'FontName','Times New Roman', 'FontSize',14);

    % 渲染
    shading interp; colormap jet;

    % 只调用一次 colorbar 并设置字体
    hcb = colorbar;
    set(hcb, 'FontName','Times New Roman', 'FontSize',13);

    % 坐标轴和刻度
    ax = gca;
    ax.LineWidth = 2;
    ax.FontName  = 'Times New Roman';
    ax.FontSize  = 13;

    % 设置范围与刻度
    xlim([5 10]);            % V 从 5 到 10
    ylim([470 520]);         % T 从 470 到 520
    xticks(5:1:10);
    yticks(470:10:520);

    view(230,30); grid on;
end


%% ==== 可视化：固定 V（单位 kPa，ΔP） ====
V_list = unique(X_all(:,1));
V_fixed_values = [V_list(1), V_list(round(end/2)), V_list(end)];
T_vals = unique(X_all(:,2)); q_vals = unique(X_all(:,3));
B = length(T_vals); C = length(q_vals);

for plot_id = 1:3
    V_fixed = V_fixed_values(plot_id);
    idx_layer = abs(X_all(:,1) - V_fixed) < 1e-6;

    T_layer = X_all(idx_layer,2);
    q_layer = X_all(idx_layer,3);
    Z_true = Y_HF_all(idx_layer) / 1e3;      % 转 kPa
    Z_pred = Y_HF_pred_single(idx_layer) / 1e3;

    T_grid      = reshape(T_layer, [C, B]);
    q_grid      = reshape(q_layer/1e6, [C, B]);  % 转 MW/m²
    Z_true_grid = reshape(Z_true, [C, B]);
    z0 = min(Z_true_grid(:));

    R2 = 1 - sum((Z_true - Z_pred).^2) / sum((Z_true - mean(Z_true)).^2);

    figure;
    surf(T_grid, q_grid,      Z_true_grid, 'EdgeColor','none'); hold on;
    scatter3(T_layer, q_layer/1e6, Z_pred,   60, 'ro', 'filled');
    surf(T_grid, q_grid, z0*ones(size(Z_true_grid)), Z_true_grid, ...
         'FaceAlpha',0.8, 'EdgeColor','none');

    xlabel('\it<T>\rm, K',         'Interpreter','tex', 'FontName','Times New Roman', 'FontSize',14);
    ylabel('\it<Q>\rm, MW',        'Interpreter','tex', 'FontName','Times New Roman', 'FontSize',14);
    zlabel('\it\DeltaP\rm, kPa', 'Interpreter','tex', 'FontName','Times New Roman', 'FontSize',14);

    title(sprintf('\\it<W>\\rm = %.1f m/s, R^{2}=%.2f', V_fixed, R2), ...
        'Interpreter','tex', 'FontName','Times New Roman', 'FontSize',14);

    % 渲染
    shading interp; colormap jet;

    % 只调用一次 colorbar 并设置字体
    hcb = colorbar;
    set(hcb, 'FontName','Times New Roman', 'FontSize',13);

    % 坐标轴和刻度
    ax = gca;
    ax.LineWidth = 2;
    ax.FontName  = 'Times New Roman';
    ax.FontSize  = 13;

    % 设置范围与刻度
    xlim([470 520]);       % T 从 470 到 520
    ylim([0.5 1.0]);       % q 从 0.5 到 1.0
    xticks(470:10:520);
    yticks(0.5:0.1:1.0);

    view(210,40); grid on;
end



