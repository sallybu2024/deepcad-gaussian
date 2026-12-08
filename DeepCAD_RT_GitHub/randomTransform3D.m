function [inputPatch,targetPatch] = randomTransform3D(inputPatch,targetPatch,transformID)
% Apply the same spatial transformation to input and target patches.
switch transformID
    case 1
    case 2
        inputPatch=rotateXY(inputPatch,1); targetPatch=rotateXY(targetPatch,1);
    case 3
        inputPatch=rotateXY(inputPatch,2); targetPatch=rotateXY(targetPatch,2);
    case 4
        inputPatch=rotateXY(inputPatch,3); targetPatch=rotateXY(targetPatch,3);
    case 5
        inputPatch=flip(inputPatch,2); targetPatch=flip(targetPatch,2);
    case 6
        inputPatch=rotateXY(flip(inputPatch,2),1); targetPatch=rotateXY(flip(targetPatch,2),1);
    case 7
        inputPatch=rotateXY(flip(inputPatch,2),2); targetPatch=rotateXY(flip(targetPatch,2),2);
    case 8
        inputPatch=rotateXY(flip(inputPatch,2),3); targetPatch=rotateXY(flip(targetPatch,2),3);
    otherwise
        error('transformID must be from 1 to 8.');
end
end
