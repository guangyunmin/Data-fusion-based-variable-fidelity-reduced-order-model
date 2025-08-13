%% 初始化
clear
clc
close all
A=length(1:1:216);
n_snapshots=A;
i=1;
for	j=1:1:216
    j
    fid = fopen("C:\Users\Gc'lou'd\OneDrive\JingdouUniversity\界面推导论文\Matlab\CFDsimulation\POD\5dLF\ex" + num2str(j) + "_chazhikuai.dat", 'r');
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
phi = phi(:, 1:n_snapshots);         
phi = phi ./ vecnorm(phi);  
orth_test = phi(:,1:10)' * phi(:,1:10);  
disp(orth_test);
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

TimCoe_LF=TimCoe;
save('TimCoe_LF.mat','TimCoe_LF')



