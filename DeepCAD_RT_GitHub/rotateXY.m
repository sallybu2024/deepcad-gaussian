function output = rotateXY(input,k)
% Rotate each Y-X plane independently; preserve the time dimension.
[H,W,T] = size(input);
if mod(k,2)==1
    output = zeros(W,H,T,'like',input);
else
    output = zeros(H,W,T,'like',input);
end
for frame = 1:T
    output(:,:,frame) = rot90(input(:,:,frame),k);
end
end
