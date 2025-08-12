%% mf_pod_no_interp_OLHS3_true1250_RBF_norm.m
% Variable-Fidelity POD (separate spatial POD; coefficient-level RBF surrogate with normalization; no field interpolation)
% - Coarse: Re = {600:100:1500}, grid 50×50
% - Fine: select 3 cases from the coarse set using discrete OLHS (maximin), grid 300×300
% - Number of POD modes: automatically chosen based on energy ratio (default threshold 0.99)
% - Bridging: each mode error Δ_m(Re) fitted with RBF; coarse-side a_c(m,Re) also fitted with RBF
% - Re = 1250: fine-grid true solution computed and compared with prediction
clc; clear; close all;

%% Parameters
energy_thr = 0.999;         % POD energy threshold (can change to 0.995/0.999)
rbf_kernel = 'gaussian';   % 'gaussian' | 'mq' | 'imq'
nugget     = 1e-12;        % RBF system stabilization term
rng(1);

%% Common geometry / physical properties
par.d   = 9.5e-3;      % Rod diameter [m]
par.p   = 12.6e-3;     % Pitch [m]
par.rho = 998;         % Density [kg/m3]
par.mu  = 1.01e-3;     % Dynamic viscosity [Pa·s]
Rrod    = par.d/2; 
A_full  = par.p^2 - pi*Rrod^2;
Pw      = 2*pi*Rrod; 
par.Dh  = 4*A_full / Pw;

%% Reynolds number sets
Re_coarse = 600:100:1500;                      % Coarse: 10 cases
Re_fine   = select_olhs_discrete(Re_coarse, 3); % Fine: 3 cases selected by OLHS (maximin)
fprintf('Fine-grid Re (optimized OLHS from coarse set): [%s]\n', num2str(Re_fine));

%% Grids (separate spaces; no interpolation)
[Nx_c,Ny_c] = deal(50,50);
[Nx_f,Ny_f] = deal(300,300);
[XXc,YYc,mask_c] = build_grid(par.p, Nx_c, Ny_c, par.d);
[XXf,YYf,mask_f] = build_grid(par.p, Nx_f, Ny_f, par.d);

%% 1) Coarse: flow fields for 6 Re + POD (energy method to choose r_c)
Uc_all = cell(numel(Re_coarse),1);
for k = 1:numel(Re_coarse)
    Uc_all{k} = solve_subchannel_uz(Re_coarse(k), XXc, YYc, mask_c, par);
    fprintf('Coarse Re=%d done.\n', Re_coarse(k));
end
Xc = build_snapshot_matrix(Uc_all, mask_c);   % n_dof_c × 6
[r_c, energy_cum_c] = choose_r_energy(Xc, energy_thr);
fprintf('Coarse POD: selected r_c=%d (cumulative energy=%.3f)\n', r_c, energy_cum_c(r_c));
[Phi_c, a_c, mean_c] = pod_from_snapshots(Xc, r_c); 
% a_c: r_c × 6 (corresponding to Re_coarse)

%% 2) Fine: flow fields for 3 Re + POD (energy method to choose r_f)
Uf_all = cell(numel(Re_fine),1);
for j = 1:numel(Re_fine)
    Uf_all{j} = solve_subchannel_uz(Re_fine(j), XXf, YYf, mask_f, par);
    fprintf('Fine   Re=%d done.\n', Re_fine(j));
end
Xf = build_snapshot_matrix(Uf_all, mask_f);  % n_dof_f × 3
[r_f, energy_cum_f] = choose_r_energy(Xf, energy_thr);
fprintf('Fine POD: selected r_f=%d (cumulative energy=%.3f)\n', r_f, energy_cum_f(r_f));
[Phi_f_full, b_f_full, mean_f] = pod_from_snapshots(Xf, r_f);

% Align to common number of modes
r = max(r_c, r_f);
Phi_f = Phi_f_full(:,1:r);
b_f   = b_f_full(1:r,:);   % r × 3

%% 3) RBF surrogates: coarse-side coefficients a_c(m,Re); bridging Δ_m(Re)
% 3.1 Coarse-side RBF (one per mode)
models_ac = cell(r,1);
for m = 1:r
    y = a_c(m,:).';                     % 6×1
    models_ac{m} = rbf_fit_1d(Re_coarse(:), y, rbf_kernel, nugget);
end

% 3.2 Bridging RBF: Δ_m(Re) = b_f(m,Re) - a_c(m,Re)@fine (fitted with 3 points)
models_delta = cell(r,1);
for m = 1:r
    a_on_fine = rbf_eval_1d(models_ac{m}, Re_fine(:)); % 3×1
    delta_samp = b_f(m,:).' - a_on_fine;               % 3×1
    models_delta{m} = rbf_fit_1d(Re_fine(:), delta_samp, rbf_kernel, nugget);
end

%% 4) At three fine-grid points: prediction vs true values
for j = 1:numel(Re_fine)
    Re_test = Re_fine(j);
    U_pred = predict_field(Re_test, models_ac, models_delta, Phi_f, mean_f, mask_f, Ny_f, Nx_f, r);
    U_true = Uf_all{j};
    report_and_plot(Re_test, U_pred, U_true, XXf, YYf, mask_f);
end

%% 5) Re*=1250: compute true value and compare
Re_star = 450;
U_pred_1250 = predict_field(Re_star, models_ac, models_delta, Phi_f, mean_f, mask_f, Ny_f, Nx_f, r);
U_true_1250 = solve_subchannel_uz(Re_star, XXf, YYf, mask_f, par);
report_and_plot(Re_star, U_pred_1250, U_true_1250, XXf, YYf, mask_f);

fprintf('\n—— Completed ——\n');

%% ===================== Local functions: main workflow =====================
function [U_pred] = predict_field(Re_test, models_ac, models_delta, Phi_f, mean_f, mask_f, Ny_f, Nx_f, r)
% Predicts a(Re_test) and Δ(Re_test) using RBF, reconstructs b_pred, and rebuilds the fine field
a_star = zeros(r,1);
d_star = zeros(r,1);
for m = 1:r
    a_star(m) = rbf_eval_1d(models_ac{m}, Re_test);
    d_star(m) = rbf_eval_1d(models_delta{m}, Re_test);
end
b_pred = a_star + d_star;
U_pred_vec = mean_f + Phi_f(:,1:r) * b_pred;
U_pred = zeros(Ny_f,Nx_f); U_pred(mask_f) = U_pred_vec;
end

function report_and_plot(Re_test, U_pred, U_true, XXf, YYf, mask_f)
U_pred_vec = U_pred(mask_f);
U_true_vec = U_true(mask_f);

relL2 = norm(U_pred_vec - U_true_vec) / (norm(U_true_vec) + eps);
mae   = mean(abs(U_pred_vec - U_true_vec));
mabs  = max(abs(U_pred_vec - U_true_vec));

clim_lo = min([min(U_true(mask_f)), min(U_pred(mask_f))]);
clim_hi = max([max(U_true(mask_f)), max(U_pred(mask_f))]);
E = zeros(size(U_pred)); E(mask_f) = abs(U_pred_vec - U_true_vec);

figure('Name', sprintf('Re=%g Prediction Comparison (RBF)', Re_test), 'Color','w');
subplot(1,3,1); plot_contour(XXf,YYf,U_true,mask_f);
caxis([clim_lo,clim_hi]); 
subplot(1,3,2); plot_contour(XXf,YYf,U_pred,mask_f);
caxis([clim_lo,clim_hi]); 
subplot(1,3,3); plot_contour(XXf,YYf,E,mask_f);
colorbar;
end

%% ===================== Local functions: RBF (normalization + LOO) =====================
function model = rbf_fit_1d(x, y, kernel, nugget)
% Fits 1D RBF with normalization and Leave-One-Out (LOO) cross-validation
x = x(:); y = y(:);
x_min = min(x); x_max = max(x); xr = x_max - x_min; if xr<=0, xr = 1; end
xn = (x - x_min) / xr;
y_mu  = mean(y); 
y_sig = std(y); if y_sig <= 0, y_sig = 1; end
yn = (y - y_mu) / y_sig;
eps_list = logspace(-2, 1, 25);
best_eps = eps_list(1); best_mse = inf; best_w = [];
for epsv = eps_list
    w = rbf_solve_weights(xn, yn, kernel, epsv, nugget);
    yhat = zeros(size(y));
    for i = 1:numel(x)
        xi = x; yi = y; xi(i) = []; yi(i) = [];
        xi_min = min(xi); xi_max = max(xi); xir = xi_max - xi_min; if xir<=0, xir=1; end
        xin = (xi - xi_min) / xir;
        yi_mu = mean(yi); yi_sig = std(yi); if yi_sig<=0, yi_sig=1; end
        yin = (yi - yi_mu) / yi_sig;
        wi = rbf_solve_weights(xin, yin, kernel, epsv, nugget);
        x0n = (x(i) - xi_min) / xir;
        y0n = rbf_eval_1d_struct(struct('x_norm',xin,'w',wi,'kernel',kernel,'eps',epsv), x0n);
        yhat(i) = y0n * yi_sig + yi_mu;
    end
    mse = mean((yhat - y).^2);
    if mse < best_mse
        best_mse = mse; best_eps = epsv; best_w = w;
    end
end
w = rbf_solve_weights(xn, yn, kernel, best_eps, nugget);
model = struct('x_min',x_min,'x_max',x_max,'xr',xr, ...
               'y_mu',y_mu,'y_sig',y_sig, ...
               'x_norm',xn,'w',w,'kernel',kernel,'eps',best_eps);
end

function w = rbf_solve_weights(xn, yn, kernel, epsv, nugget)
n = numel(xn);
Phi = zeros(n,n);
for i = 1:n
    for j = 1:n
        r = abs(xn(i) - xn(j));
        Phi(i,j) = rbf_kernel_eval(r, kernel, epsv);
    end
end
Phi = Phi + nugget*eye(n);
w = Phi \ yn;
end

function yq = rbf_eval_1d(model, xq)
xq = xq(:);
xqn = (xq - model.x_min) / model.xr;
yqn = rbf_eval_1d_struct(model, xqn);
yq  = yqn * model.y_sig + model.y_mu;
end

function yqn = rbf_eval_1d_struct(model, xqn)
xqn = xqn(:);
n = numel(model.x_norm);
Phiq = zeros(numel(xqn), n);
for i = 1:numel(xqn)
    for j = 1:n
        r = abs(xqn(i) - model.x_norm(j));
        Phiq(i,j) = rbf_kernel_eval(r, model.kernel, model.eps);
    end
end
yqn = Phiq * model.w;
end

function val = rbf_kernel_eval(r, kernel, epsv)
switch lower(kernel)
    case 'gaussian'
        val = exp( -(epsv*r).^2 );
    case 'mq'            % multiquadric
        val = sqrt( 1 + (epsv*r).^2 );
    case 'imq'           % inverse multiquadric
        val = 1 ./ sqrt( 1 + (epsv*r).^2 );
    otherwise
        error('Unknown RBF kernel: %s', kernel);
end
end

%% ===================== Local functions: POD / grid / solver =====================
function [r, energy_cum] = choose_r_energy(X, thr)
% Selects number of POD modes based on cumulative energy threshold
Xc = X - mean(X,2);
[~,S,~] = svd(Xc,'econ');
svals = diag(S);
energy = svals.^2; E = sum(energy) + eps;
energy_cum = cumsum(energy) / E;
r = find(energy_cum >= thr, 1, 'first');
if isempty(r), r = length(svals); end
end

function [Phi, a, meanField] = pod_from_snapshots(X, rloc)
meanField = mean(X,2);
Xc = X - meanField;
[U,~,~] = svd(Xc,'econ');
Phi = U(:,1:rloc);
a = Phi' * Xc;                        % r × n_snap
end

function [XX,YY,mask] = build_grid(p, Nx, Ny, d)
% Builds structured grid with rod geometry mask
x = linspace(-p/2, p/2, Nx);
y = linspace(-p/2, p/2, Ny);
[XX,YY] = meshgrid(x,y);
Rrod = d/2;
rod_centers = [ -p/2, -p/2;  p/2, -p/2;  -p/2,  p/2;  p/2,  p/2 ];
mask = true(Ny,Nx);
for kk = 1:4
    xc = rod_centers(kk,1); yc = rod_centers(kk,2);
    mask = mask & ((XX-xc).^2 + (YY-yc).^2 >= Rrod^2);
end
end

function X = build_snapshot_matrix(U_cells, mask)
% Builds snapshot matrix from flow fields
n = numel(U_cells);
nFluid = nnz(mask);
X = zeros(nFluid, n);
for ii = 1:n
    X(:,ii) = U_cells{ii}(mask);
end
end

function U = solve_subchannel_uz(Re, XX, YY, isFluid, par)
% Solves axial velocity field for given Re using finite difference
Ny = size(XX,1); Nx = size(XX,2);
x = XX(1,:); y = YY(:,1); dx = x(2)-x(1); dy = y(2)-y(1);
Utarget = Re * par.mu / (par.rho * par.Dh);
N = Nx*Ny; idx = reshape(1:N, Ny, Nx);
tol_rel = 1e-3; max_outer = 10;
f_est = 0.316 * Re^(-0.25);
dPdz  = -f_est * par.rho * Utarget^2 / (2*par.Dh);
A_full = par.p^2 - pi*(par.d/2)^2;

for outer = 1:max_outer
    I=zeros(5*N,1);J=I;V=I;b=zeros(N,1);ptr=1;
    for i=1:Ny
      for j=1:Nx
        id = idx(i,j);
        if ~isFluid(i,j)
          I(ptr)=id;J(ptr)=id;V(ptr)=1;b(id)=0;ptr=ptr+1;
        else
          aP=0; neigh=[i,j+1; i,j-1; i+1,j; i-1,j];
          for k2=1:4
            ii=neigh(k2,1); jj=neigh(k2,2);
            if ii<1||ii>Ny||jj<1||jj>Nx, continue; end
            if ~isFluid(ii,jj), aP=aP+par.mu/dx^2; continue; end
            coeff = (k2<=2)*(par.mu/dx^2) + (k2>=3)*(par.mu/dy^2);
            aP=aP+coeff; I(ptr)=id;J(ptr)=idx(ii,jj);V(ptr)=-coeff;ptr=ptr+1;
          end
          I(ptr)=id;J(ptr)=id;V(ptr)=aP;b(id)=-dPdz;ptr=ptr+1;
        end
      end
    end
    I=I(1:ptr-1);J=J(1:ptr-1);V=V(1:ptr-1);
    A=sparse(I,J,V,N,N); uvec=A\b; U=reshape(uvec,Ny,Nx); U(~isFluid)=0;

    Q = sum(U(isFluid),'all')*dx*dy;
    Uavg = Q / (par.p^2 - pi*(par.d/2)^2);
    if abs(Uavg/Utarget - 1) < tol_rel, break; end
    dPdz = dPdz * (Utarget / Uavg);
end
end

function picks = select_olhs_discrete(cands, m)
% Selects m points from discrete candidates using maximin (ties resolved by Audze–Eglais)
cands = cands(:).'; 
n = numel(cands); idx_all = 1:n;
best_score = -inf; best_AE = -inf; best_set = [];
x = (cands - min(cands)) / (max(cands)-min(cands) + eps);
comb = nchoosek(idx_all, m);
for ii = 1:size(comb,1)
    sel = comb(ii,:); xs = x(sel);
    D = abs(xs(:)-xs(:).'); D = D + diag(inf(size(D,1),1));
    dmin = min(D(:)); % maximin
    AE = 0; for a=1:m-1, for b=a+1:m, AE = AE + 1/((xs(a)-xs(b))^2 + eps); end, end
    score = dmin;
    if score > best_score || (abs(score-best_score)<1e-12 && -AE > best_AE)
        best_score = score; best_AE = -AE; best_set = sel;
    end
end
picks = sort(cands(best_set));
end

function plot_contour(XX,YY,U,mask)
% Plots contour of flow field with masked solid regions
Uplot = U; Uplot(~mask) = NaN;
contourf(XX*1e3, YY*1e3, Uplot, 40, 'LineColor','none');
axis equal tight; colorbar; colormap(jet);
xlabel('\it{X}\rm, mm', 'FontName', 'Times New Roman', 'FontSize', 14);
ylabel('\it{Y}\rm, mm', 'FontName', 'Times New Roman', 'FontSize', 14);
set(gca, 'FontName', 'Times New Roman', 'FontSize', 14);
set(gca, 'LineWidth', 1.5);  % Thicker axis lines
box on   % Show top and right axis lines
end
