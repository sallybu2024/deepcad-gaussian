function [loss,gradients] = modelGradients(net,dlX,dlY)
% Combined L1 and MSE loss.
dlYPred = forward(net,dlX);
l1Loss = mean(abs(dlYPred-dlY),'all');
mseLoss = mean((dlYPred-dlY).^2,'all');
loss = 0.5*l1Loss + 0.5*mseLoss;
gradients = dlgradient(loss,net.Learnables);
end
