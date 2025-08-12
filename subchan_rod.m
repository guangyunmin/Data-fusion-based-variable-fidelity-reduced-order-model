%% full_subchannel_laminar_flow.m
% Full 4-rod subchannel laminar flow solver
% Constant viscosity, Poiseuille-type, no turbulence model
% Volume flow rate conservation, outputs velocity contour plot

clc; clear; close all;

%% 1. Geometry & fluid properties
d       = 9.5e-3;      % Rod diameter [m]
p       = 12.6e-3;     % Pitch [m]
Re      = 1500;        % Reynolds number (used only for defining Utarget)
rho     = 998;         % Density [kg/m³]
mu      = 1.01e-3;     % Dynamic viscosity [Pa·s]

% Hydraulic diameter (same as before)
Rrod    = d/2;
A_full  = p^2 - pi*Rrod^2;
Pw      =  2*pi*Rrod;
Dh      = 4*A_full / Pw;
Utarget = Re * mu / (rho*Dh);

%% 2. Grid & mask
Nx = 20; Ny = 20;
x  = linspace(-p/2, p/2, Nx);
y  = linspace(-p/2, p/2, Ny);
[XX, YY] = meshgrid(x, y);
dx = x(2)-x(1); dy = y(2)-y(1);

rod_centers = [ -p/2, -p/2;  p/2, -p/2;  -p/2,  p/2;  p/2,  p/2 ];
isFluid = true(Ny,Nx);
for k = 1:4
    xc = rod_centers(k,1); yc = rod_centers(k,2);
    isFluid = isFluid & ((XX-xc).^2 + (YY-yc).^2 >= Rrod^2);
end

A_calc = sum(isFluid(:))*dx*dy;

%% 3. Pressure-drop iteration & laminar flow solution
tol_rel   = 1e-3;    max_outer = 10;
N = Nx*Ny;
idx = reshape(1:N, Ny, Nx);

% Initial pressure drop (Blasius estimate, for initial guess)
f_est = 0.316 * Re^(-0.25);
dPdz  = -f_est * rho * Utarget^2 / (2*Dh);

for outer = 1:max_outer
    % Direct solution for steady laminar viscous flow: μ_eff = μ constant
    I = []; J = []; V = []; b = zeros(N,1);
    % Preallocate for at most 5*N nonzero elements
    I = zeros(5*N,1); J = I; V = I; ptr = 1;
    
    for i = 1:Ny
      for j = 1:Nx
        id = idx(i,j);
        if ~isFluid(i,j)
          % Wall or rod interior: u = 0
          I(ptr)=id; J(ptr)=id; V(ptr)=1; b(id)=0; ptr=ptr+1;
        else
          % Fluid cell: constant viscosity Laplacian operator
          aP = 0;
          neigh = [i,j+1; i,j-1; i+1,j; i-1,j];
          for k2 = 1:4
            ii = neigh(k2,1); jj = neigh(k2,2);
            if ii<1||ii>Ny||jj<1||jj>Nx, continue; end
            if ~isFluid(ii,jj)
              % Adjacent solid: Dirichlet u = 0
              aP = aP + mu/dx^2;  
              continue;
            end
            if k2<=2
              coeff = mu/dx^2;
            else
              coeff = mu/dy^2;
            end
            aP = aP + coeff;
            I(ptr)=id; J(ptr)=idx(ii,jj); V(ptr)=-coeff; ptr=ptr+1;
          end
          % Central coefficient
          I(ptr)=id; J(ptr)=id; V(ptr)=aP; b(id)=-dPdz; ptr=ptr+1;
        end
      end
    end
    
    I = I(1:ptr-1); J = J(1:ptr-1); V = V(1:ptr-1);
    A = sparse(I,J,V,N,N);
    U = reshape(A\b, Ny, Nx);
    U(~isFluid) = 0;
    
    % Compute volumetric flow rate and mean velocity
    Q    = sum(U(isFluid)) * dx * dy;
    Uavg = Q / A_full;
    fprintf('Outer %d: Uavg=%.5f m/s (target=%.5f)\n', outer, Uavg, Utarget);
    if abs(Uavg/Utarget - 1) < tol_rel, break; end
    
    % Update pressure drop
    dPdz = dPdz * (Utarget / Uavg);
end

%% 4. Plot velocity contour

figure;
Uplot = U; 
Uplot(~isFluid) = NaN;  % Set solid regions to NaN
contourf(XX*1e3, YY*1e3, Uplot, 40, 'LineColor','none');
axis equal tight; colorbar; colormap(jet);
xlabel('\it{X}\rm, mm', 'FontName', 'Times New Roman', 'FontSize', 14);
ylabel('\it{Y}\rm, mm', 'FontName', 'Times New Roman', 'FontSize', 14);
set(gca, 'FontName', 'Times New Roman', 'FontSize', 14);
set(gca, 'LineWidth', 1.5);  % Thicker axis lines
box on   % Show top and right axis lines
set(gca, 'LooseInset', max(get(gca,'TightInset'), 0.02))  % Reduce white margins

hold on
% % Horizontal grid lines (only in fluid regions)
% for i = 1:size(XX,1)
%     idx = isFluid(i,:); 
%     plot(XX(i,idx)*1e3, YY(i,idx)*1e3, 'k-', 'LineWidth', 0.5);
% end
% % Vertical grid lines (only in fluid regions)
% for j = 1:size(XX,2)
%     idx = isFluid(:,j);
%     plot(XX(idx,j)*1e3, YY(idx,j)*1e3, 'k-', 'LineWidth', 0.5);
% end
% hold off

%% 4.2 Velocity profile along x = p/2

[~, j0] = min(abs(x));                % x ≈ 0
y0  = y( isFluid(:,j0) );
U0  = U( isFluid(:,j0), j0 );

figure           % Overlay on the same figure
plot(y0*1e3/max(y0*1e3), U0, 'r-', 'LineWidth',1.5);
legend('x = 0');

%% 4.0 Grid illustration only
A = y0*1e3/max(y0*1e3)+1;
figure; 
axis equal tight;
xlabel('\it{X}\rm, mm', 'FontName', 'Times New Roman', 'FontSize', 14);
ylabel('\it{Y}\rm, mm', 'FontName', 'Times New Roman', 'FontSize', 14);
set(gca, 'FontName', 'Times New Roman', 'FontSize', 14);
set(gca, 'LineWidth', 1.5);  % Thicker axis lines
box on   % Show top and right axis lines
hold on

% —— Draw quarter-cylinders (LightSkyBlue) in four corners ——
Rrod  = d/2;                     
thetaBL = linspace(0,     pi/2, 200);   % Lower-left 1/4 circle
thetaBR = linspace(pi/2,  pi,   200);   % Lower-right 1/4 circle
thetaTL = linspace(-pi/2, 0,    200);   % Upper-left 1/4 circle
thetaTR = linspace(pi,    3*pi/2,200);  % Upper-right 1/4 circle
colSky = [0.678, 0.847, 0.902];         % LightSkyBlue

% Circle centers (matching geometry)
centers = [ -p/2, -p/2;   % Lower-left
            +p/2, -p/2;   % Lower-right
            -p/2, +p/2;   % Upper-left
            +p/2, +p/2 ]; % Upper-right

% Draw each sector (arc + corner point)
% Lower-left
xc = centers(1,1); yc = centers(1,2);
xarc = xc + Rrod*cos(thetaBL);  yarc = yc + Rrod*sin(thetaBL);
fill([xc, xarc, xc]*1e3, [yc, yarc, yc]*1e3, colSky, 'EdgeColor','none');

% Lower-right
xc = centers(2,1); yc = centers(2,2);
xarc = xc + Rrod*cos(thetaBR);  yarc = yc + Rrod*sin(thetaBR);
fill([xc, xarc, xc]*1e3, [yc, yarc, yc]*1e3, colSky, 'EdgeColor','none');

% Upper-left
xc = centers(3,1); yc = centers(3,2);
xarc = xc + Rrod*cos(thetaTL);  yarc = yc + Rrod*sin(thetaTL);
fill([xc, xarc, xc]*1e3, [yc, yarc, yc]*1e3, colSky, 'EdgeColor','none');

% Upper-right
xc = centers(4,1); yc = centers(4,2);
xarc = xc + Rrod*cos(thetaTR);  yarc = yc + Rrod*sin(thetaTR);
fill([xc, xarc, xc]*1e3, [yc, yarc, yc]*1e3, colSky, 'EdgeColor','none');

% Horizontal grid lines (only in fluid regions)
for i = 1:size(XX,1)
    idx = isFluid(i,:);
    plot(XX(i,idx)*1e3, YY(i,idx)*1e3, 'k-', 'LineWidth', 0.5);
end
% Vertical grid lines (only in fluid regions)
for j = 1:size(XX,2)
    idx = isFluid(:,j);
    plot(XX(idx,j)*1e3, YY(idx,j)*1e3, 'k-', 'LineWidth', 0.5);
end

hold off
