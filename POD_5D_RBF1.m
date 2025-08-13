%% 初始化
clear
clc
close all
A=length(1:1:216);
n_snapshots=A;
i=1;
for	j=1:1:216
    j
    fid = fopen("C:\Users\Gc'lou'd\OneDrive\JingdouUniversity\界面推导论文\Matlab\CFDsimulation\POD\5d\ex" + num2str(j) + "_chazhikuai.dat", 'r');
    puvwt=[];
    for l=1:19493
        thead{l} = fgetl(fid);
    end
    nzone=0;
    %% 开始循环读取多个zone了
    while ~feof(fid)
        nzone=nzone+1; %zone数量+1
        nzone
        iz=0;
        clear zonehead;
        %读取每个zone的文字信息，读取到" DT=(SINGLE SINGLE SINGLE SINGLE )"那一行说明读取完了，跳出循环
        while true
            temphead=fgetl(fid);
            qqstr=length(str2num(temphead));
            if qqstr>0
                break
            end
            iz=iz+1;
            zonehead{iz}=temphead;
        end
        allzonehead{nzone}=zonehead;
        xf5data=str2num(temphead);
        for izl=1:length(zonehead)
            headdata=zonehead{izl};
            if  headdata(1:2)==' I'
                break
            end
        end
        qq=zonehead{izl};
        nequal=find(qq=='=');
        ndouhao=find(qq==',');
        Nnodes=str2double(qq(nequal(1)+1:ndouhao(1)-1))*str2double(qq(nequal(1)+1:ndouhao(1)-1));
        allNnodes(nzone)=Nnodes;
        %根据网格数目，读取x，y，z，T
        xtemp	=	fscanf(fid,'%lf',[1,Nnodes-5]);	%	    x	coordinate
        x{nzone}=[xf5data,xtemp];
        y{nzone}	=	fscanf(fid,'%lf',[1,Nnodes]);
        z{nzone}	=	fscanf(fid,'%lf',[1,Nnodes]);
        p	=	fscanf(fid,'%lf',[1,Nnodes]);	%		p	pressure
        u	=	fscanf(fid,'%lf',[1,Nnodes]);	%		u	velocity
        v   =   fscanf(fid,'%lf',[1,Nnodes]);	%	    v	velocity
        w   =   fscanf(fid,'%lf',[1,Nnodes]);	%	    w	velocity
        t	=	fscanf(fid,'%lf\n',[1,Nnodes]);	%		p	pressure
        puvwt=[puvwt,p,u,v,w,t];
    end
    PUVWT(i,:)=puvwt; %将不同时刻的压强、速度数据集中在一起
    fclose(fid);
    i=i+1;
end
mean_PUVWT=mean(PUVWT,1);
PUVWT=PUVWT-mean(PUVWT,1);
C = PUVWT * PUVWT' / n_snapshots;
[beta, lmd] = svd(C);
phi = PUVWT' * beta;
GridNum	=	size(PUVWT,2);
% ==== 正交归一化 POD 模态基（phi' * phi = I） ====
phi = phi(:, 1:n_snapshots);         % 只保留有效模态
phi = phi ./ vecnorm(phi);  
orth_test = phi(:,1:10)' * phi(:,1:10);  % 验证前10个模态是否正交
disp(orth_test);

% POD 模态系数
TimCoe = PUVWT * phi; 
%% Plot energy distribution
kt = 0;
for i=1:size(lmd,1)
    k(i) = lmd(i,i);
    kt = kt+k(i);
end
a=0;
for i=1:size(lmd,1)
    a = a+k(i);
    ks(i) = a/kt;
end

xx = linspace(1,size(lmd,1),size(lmd,1));
figure (1)
plot(xx(1:21),log10(k(1:21)),'ko');
xlabel('N','Interpreter','latex');
ylabel('$lg(\lambda)$','Interpreter','latex')
figure (2)
plot(xx,ks,'ko');

%% 重构流场
Coff_re = xlsread('coeff_5d_rbf.xlsx');
Coff_re=Coff_re';
for i=1:5
    phi_Pod(:,i)=phi(:,i);
end

for i=1:5
    TimCoe_Pod(:,i)=Coff_re(:,i);
end

PUVWT_Pod = TimCoe_Pod*phi_Pod'+mean_PUVWT;


mkdir('D:\POD\5d\PODROM_5d_rbf_mode');
for im=1:10 %前10个模态，可以修改数字
   
    fid3=fopen(['D:\POD\5d\PODROM_5d_rbf_mode\',num2str(im),'.dat'],'w');
    for j=1:length(thead)
        fprintf(fid3,'%s\n',thead{j});
    end
    for izone=1:nzone
        for j=1:length(allzonehead{izone})
            zonehead=allzonehead{izone};
            fprintf(fid3,'%s\n',zonehead{j});
        end

        fprintf(fid3,'%f %f %f %f %f\n',x{izone});
        fprintf(fid3,'%f %f %f %f %f\n',y{izone});
        fprintf(fid3,'%f %f %f %f %f\n',z{izone});
        fprintf(fid3,'%f %f %f %f %f\n',phi((5*sum(allNnodes(1:izone))-5*allNnodes(izone)+1):(5*sum(allNnodes(1:izone))-4*allNnodes(izone)),im));
        fprintf(fid3,'%f %f %f %f %f\n',phi((5*sum(allNnodes(1:izone))-4*allNnodes(izone)+1):(5*sum(allNnodes(1:izone))-3*allNnodes(izone)),im));
        fprintf(fid3,'%f %f %f %f %f\n',phi((5*sum(allNnodes(1:izone))-3*allNnodes(izone)+1):(5*sum(allNnodes(1:izone))-2*allNnodes(izone)),im));
        fprintf(fid3,'%f %f %f %f %f\n',phi((5*sum(allNnodes(1:izone))-2*allNnodes(izone)+1):(5*sum(allNnodes(1:izone))-allNnodes(izone)),im));
        fprintf(fid3,'%f %f %f %f %f\n',phi((5*sum(allNnodes(1:izone))-allNnodes(izone)+1):(5*sum(allNnodes(1:izone))),im));

        
    end
    fclose(fid3);
end


mkdir('D:\POD\5d\PODROM_5d_前5阶_RBF流场');
for im=[122,666,1210] %前10个模态，可以修改数字
   
    fid4=fopen(['D:\POD\5d\PODROM_5d_前5阶_RBF流场\',num2str(im),'.dat'],'w');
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

