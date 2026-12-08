function paddedPatch = padPatch3D(patch,targetY,targetX,targetT)
% Symmetrically zero-pad a Y-X-time patch.
[currentY,currentX,currentT] = size(patch);
padY = targetY-currentY; padX = targetX-currentX; padT = targetT-currentT;
if padY<0 || padX<0 || padT<0
    error('Target dimensions must be >= input dimensions.');
end
y0=floor(padY/2); x0=floor(padX/2); t0=floor(padT/2);
paddedPatch = zeros(targetY,targetX,targetT,'like',patch);
paddedPatch(y0+1:y0+currentY,x0+1:x0+currentX,t0+1:t0+currentT) = patch;
end
