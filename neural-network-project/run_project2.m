%% MATH 3710 -- Project 2 (digits 5-9): STARTER.
%  This is the practice program run_practice2.m for the digits 5-9, with six places marked  YOUR CODE
%  (search for the words YOUR CODE): the two steps of the forward pass, the three steps of backpropagation
%  and the gradient-descent step.  They are in the local functions at the end of this file and in the
%  training loop of Q4.  You may take any part of run_practice2.m, including whole functions.
%  The checks (assert) stop the script with a message as long as a place is still empty or wrong.
%  Open this file in MATLAB and press Run (keep the folders of the package together).  It reads
%  ../data/optdigits.csv and writes into ../report/ the files answers.tex, output.txt and the figures
%  (the practice program writes to ../practice_report/).
%  While you work on the forward pass you can set CHECKPOINT = true: the program then stops after Q2.
%
%  Sections Q1-Q4 follow the handout.  Every numbered answer is appended to the
%  list R with addans(R, 'id', value) and written to answers.tex at the end.

clear; close all;

% ---------------------------------------------------------------- settings
DIGITS     = [5 6 7 8 9];              % Project 2 (the practice project uses [0 1 2 3 4])
NHID       = 16;                       % number of hidden neurons N
SEED       = 20261161;                 % seed of the fixed starting weights
ALPHAS     = [0.01 1 20];              % the three step sizes of gradient descent (Q4)
T          = 500;                      % number of gradient-descent steps
CHECKPOINT = false;                    % set true to stop after Q2 and write what exists (useful while you work on the forward pass)
here = fileparts(mfilename('fullpath')); if isempty(here), here = pwd; end
root = fullfile(here, '..');                        % the unzipped package: code/, data/, practice_report/, report/
if ~isfolder(fullfile(root, 'data')), root = here; end   % the .m files were copied alone: data and output next to them
DATA = fullfile(root, 'data', 'optdigits.csv');
if ~isfile(DATA), DATA = fullfile(here, 'optdigits.csv'); end   % ... or optdigits.csv right next to the .m files
OUT  = fullfile(root, 'report');  if ~exist(OUT, 'dir'), mkdir(OUT); end
fig  = @(name) fullfile(OUT, name);
R = cell(0, 2);                        % the list of answers

%% ================================================================ Q1  data and the linear model of Project 1
D = load_digits(DATA, DIGITS);
Xtr = D.Xtr;  ytr = D.ytr;  ctr = D.ctr;
Xval = D.Xval; yval = D.yval; cval = D.cval;
Xte = D.Xte;  yte = D.yte;  cte = D.cte;
ntr = numel(ytr); nval = numel(yval); nte = numel(yte);
K = numel(DIGITS);                     % number of classes (5)
n = size(Xtr, 2);                      % number of pixels (64)

R = addans(R, 'Q1.ntr', ntr); R = addans(R, 'Q1.nval', nval); R = addans(R, 'Q1.nte', nte);
for j = 1:K                            % images of each class in each set
    R = addans(R, sprintf('Q1.d%d', j), DIGITS(j));
    R = addans(R, sprintf('Q1.ctr%d', j),  sum(ctr == j));
    R = addans(R, sprintf('Q1.cval%d', j), sum(cval == j));
    R = addans(R, sprintf('Q1.cte%d', j),  sum(cte == j));
end

mu = mean(Xtr, 1);                     % the mean image (1 x 64), training set only
Ztr = Xtr - mu;  Zval = Xval - mu;  Zte = Xte - mu;      % centered data
Y = double(ctr(:) == (1:K));           % label matrix: one 1 per row, in the column of the class

first = zeros(1, K); means = zeros(K, 64);
for j = 1:K
    first(j) = find(ytr == DIGITS(j), 1);                % first training image of each digit
    means(j, :) = mean(Xtr(ytr == DIGITS(j), :), 1);      % mean image of each digit
end
titles = [arrayfun(@(d) sprintf('digit %d', d), DIGITS, 'UniformOutput', false), ...
          arrayfun(@(d) sprintf('mean of %ds', d), DIGITS, 'UniformOutput', false)];
show_digits([Xtr(first, :); means], titles, fig('fig_Q1_samples.png'), K);

% the linear model of Project 1 (Q2 there): least squares on A = [1 Z], W = A^+ Y
Wlin = pinv(design(Ztr)) * Y;
[~, pred_lin_tr]  = max(design(Ztr)  * Wlin, [], 2);
[~, pred_lin_val] = max(design(Zval) * Wlin, [], 2);
[~, pred_lin_te]  = max(design(Zte)  * Wlin, [], 2);
lin_errtr = count_errors(pred_lin_tr, ctr); lin_errval = count_errors(pred_lin_val, cval); lin_errte = count_errors(pred_lin_te, cte);
R = addans(R, 'Q1.lin_errtr',  lin_errtr);
R = addans(R, 'Q1.lin_errval', lin_errval);
R = addans(R, 'Q1.lin_errte',  lin_errte);
R = addans(R, 'Q1.lin_pctte',  100 * lin_errte / nte);

%% ================================================================ Q2  the network and one forward pass (Lectures 19-20)
[W1, b1, W2, b2] = init_weights(n, NHID, K, SEED);       % the fixed starting weights
R = addans(R, 'Q2.n', n); R = addans(R, 'Q2.N', NHID); R = addans(R, 'Q2.K', K);
R = addans(R, 'Q2.nparams', numel(W1) + numel(b1) + numel(W2) + numel(b2));

[Z1, H, S] = forward(Ztr(1, :), W1, b1, W2, b2);         % the first training image alone
[P, LOGP] = softmax_rows(S);
R = addans(R, 'Q2.true1', ytr(1));
R = addans(R, 'Q2.active1', sum(H > 0));                 % hidden neurons that are "on" for this image
for j = 1:K
    R = addans(R, sprintf('Q2.s%d', j), S(1, j));        % the five scores
    R = addans(R, sprintf('Q2.p%d', j), P(1, j));        % the five probabilities
end
[~, jmax] = max(S(1, :));
R = addans(R, 'Q2.pred1', DIGITS(jmax));
R = addans(R, 'Q2.loss1', mean_loss(S, Y(1, :)));        % loss of this image: -ln(probability of the true class)

[Z1, H, S] = forward(Ztr, W1, b1, W2, b2);               % all training images
loss0 = mean_loss(S, Y);
R = addans(R, 'Q2.loss0', loss0);                        % mean loss at the starting weights
R = addans(R, 'Q2.errtr0', count_errors(predict_net(Ztr, W1, b1, W2, b2), ctr));
R = addans(R, 'Q2.lnK', log(K));                         % the loss of a model that gives every class probability 1/K

if CHECKPOINT                          % checkpoint: write the answers of Q1-Q2 and stop here
    write_answers(R, fullfile(OUT, 'answers.tex'));
    fprintf('CHECKPOINT: %d answers of Q1-Q2 written to %s; set CHECKPOINT = false to run everything.\n', size(R, 1), fullfile(OUT, 'answers.tex'));
    return
end

%% ================================================================ Q3  backpropagation and its check (Lectures 21-22)
[gW1, gb1, gW2, gb2] = gradients(Ztr, Y, W1, b1, W2, b2);
R = addans(R, 'Q3.gW2_11',   gW2(1, 1));
R = addans(R, 'Q3.gb2_1',    gb2(1));
R = addans(R, 'Q3.gW1_1_29', gW1(1, 29));                % neuron 1, pixel 29 (row 4, column 5 of the image)
R = addans(R, 'Q3.gb1_1',    gb1(1));
R = addans(R, 'Q3.normgW1',  norm(gW1, 'fro'));          % Frobenius norms
R = addans(R, 'Q3.normgW2',  norm(gW2, 'fro'));

% central differences (Lecture 22): change one weight by +h and by -h, all the others fixed
hstep = 1e-6;
theta = {W1, b1, W2, b2};
G     = {gW1, gb1, gW2, gb2};
maxdiff = 0;
for q = 1:4
    for e = 1:numel(theta{q})
        tp = theta; tm = theta;
        tp{q}(e) = tp{q}(e) + hstep;
        tm{q}(e) = tm{q}(e) - hstep;
        [~, ~, Sp] = forward(Ztr, tp{1}, tp{2}, tp{3}, tp{4});
        [~, ~, Sm] = forward(Ztr, tm{1}, tm{2}, tm{3}, tm{4});
        num = (mean_loss(Sp, Y) - mean_loss(Sm, Y)) / (2 * hstep);
        maxdiff = max(maxdiff, abs(num - G{q}(e)));
        if q == 3 && e == 1
            R = addans(R, 'Q3.num_W2_11', num);          % the central difference for the entry (1,1) of W2
        end
    end
end
R = addans(R, 'Q3.maxdiff', maxdiff);                    % largest |central difference - backpropagation| over all weights
R = addans(R, 'Q3.gradok', double(maxdiff < 1e-6));
assert(maxdiff < 1e-6, 'Q3: backpropagation does not agree with the central differences (largest difference %g): correct the function gradients before training', maxdiff);

%% ================================================================ Q4  training and the result (Lectures 9, 22)
REC = [1 10 100 500];                  % steps at which the loss is reported
nA = numel(ALPHAS);
Lhist = zeros(nA, T + 1);              % Lhist(a, t+1) = mean training loss after t steps with ALPHAS(a)
errtr = zeros(1, nA); errval = zeros(1, nA); errte = zeros(1, nA);
nets = cell(nA, 4);
for a = 1:nA
    alpha = ALPHAS(a);
    [W1, b1, W2, b2] = init_weights(n, NHID, K, SEED);   % every run starts from the same weights
    Lhist(a, 1) = loss0;
    for t = 1:T
        [gW1, gb1, gW2, gb2] = gradients(Ztr, Y, W1, b1, W2, b2);
        W1 = W1 - alpha * gW1;
        b1 = b1 - alpha * gb1;              % YOUR CODE 6 (gradient descent): one step of size alpha in all four blocks of weights at once
        W2 = W2 - alpha * gW2; 
        b2 = b2 - alpha * gb2;              % YOUR CODE 6 (gradient descent)
        [~, ~, S] = forward(Ztr, W1, b1, W2, b2);
        Lhist(a, t + 1) = mean_loss(S, Y);
        assert(t > 1 || Lhist(a, 2) ~= Lhist(a, 1), 'Q4: the loss did not change after the first step -- are the weights updated?');
    end
    nets(a, :) = {W1, b1, W2, b2};
    for t = REC
        R = addans(R, sprintf('Q4.a%d_L%d', a, t), Lhist(a, t + 1));
    end
    R = addans(R, sprintf('Q4.a%d_ups', a), sum(Lhist(a, 2:end) > Lhist(a, 1:end-1)));   % steps at which the loss went up
    errtr(a)  = count_errors(predict_net(Ztr,  W1, b1, W2, b2), ctr);
    errval(a) = count_errors(predict_net(Zval, W1, b1, W2, b2), cval);
    errte(a)  = count_errors(predict_net(Zte,  W1, b1, W2, b2), cte);
    R = addans(R, sprintf('Q4.a%d_errtr', a),  errtr(a));
    R = addans(R, sprintf('Q4.a%d_errval', a), errval(a));
    R = addans(R, sprintf('Q4.a%d_errte', a),  errte(a));
end

% model selection on the validation set: fewest validation errors (tie -> the smaller step)
[~, best] = min(errval);
[W1, b1, W2, b2] = nets{best, :};
pred_net_te = predict_net(Zte, W1, b1, W2, b2);
R = addans(R, 'Q4.astar',  ALPHAS(best));
R = addans(R, 'Q4.errtr',  errtr(best));
R = addans(R, 'Q4.errval', errval(best));
R = addans(R, 'Q4.errte',  errte(best));
R = addans(R, 'Q4.pctte',  100 * errte(best) / nte);
R = addans(R, 'Q4.diff',   lin_errte - errte(best));               % > 0: the network makes fewer test errors
R = addans(R, 'Q4.ndiff',  sum(pred_net_te(:) ~= pred_lin_te(:)));  % test images on which the two models disagree

f4 = figure('Visible', 'off', 'Color', 'w', 'Position', [100 100 620 400]);
semilogy(0:T, Lhist', 'LineWidth', 1.2); grid on;
xlabel('gradient-descent steps'); ylabel('mean training loss (logarithmic axis)');
legend(arrayfun(@(v) sprintf('step %g', v), ALPHAS, 'UniformOutput', false), 'Location', 'best');
title('Q4: the training loss for three step sizes', 'FontWeight', 'normal');
print(f4, '-dpng', '-r150', fig('fig_Q4_loss.png')); close(f4);

%% ================================================================ write everything
write_answers(R, fullfile(OUT, 'answers.tex'));
fid = fopen(fullfile(OUT, 'output.txt'), 'w');
fprintf(fid, 'MATH 3710 Project 2 -- output of the program (digits %s)\n', strtrim(sprintf('%d ', DIGITS)));
if maxdiff < 1e-6, verdict = 'PASSED'; else, verdict = 'FAILED'; end
fprintf(fid, 'gradient check: largest difference %.3e -> %s\n', maxdiff, verdict);
for a = 1:nA
    fprintf(fid, 'step %g: final loss %.4g, errors train/validation/test = %d / %d / %d\n', ALPHAS(a), Lhist(a, T + 1), errtr(a), errval(a), errte(a));
end
fprintf(fid, 'chosen step (fewest validation errors): %g\n', ALPHAS(best));
fprintf(fid, 'network: errors train/validation/test = %d / %d / %d\n', errtr(best), errval(best), errte(best));
fprintf(fid, 'linear model of Project 1: errors train/validation/test = %d / %d / %d\n', lin_errtr, lin_errval, lin_errte);
fclose(fid);
fprintf('digits %s: %d answers written to %s\n', mat2str(DIGITS), size(R, 1), fullfile(OUT, 'answers.tex'));
type(fullfile(OUT, 'output.txt'));

%% ================================================================ local functions: the network
function [Z1, H, S] = forward(X, W1, b1, W2, b2)   % forward pass for all the rows of X at once (Lecture 20)
Z1 = X * W1' + b1;                               % YOUR CODE 1 (forward pass): the pre-activations of the hidden layer, m x N (Lecture 20)
H  = max(Z1, 0);                               % YOUR CODE 1 (forward pass): the hidden layer, ReLU of Z1, m x N
assert(isequal(size(H), [size(X, 1) size(W1, 1)]), 'forward: H must have one row per image and one column per hidden neuron');
S  = H * W2' + b2;                               % YOUR CODE 2 (forward pass): the scores, one row per image, m x K (no activation on the output)
assert(isequal(size(S), [size(X, 1) size(W2, 1)]), 'forward: S must have one row per image and one column per class');
end

function L = mean_loss(S, Y)           % cross-entropy loss, averaged over the images (Definition 19.6)
[~, LOGP] = softmax_rows(S);
L = -sum(sum(Y .* LOGP)) / size(S, 1);
end

function [gW1, gb1, gW2, gb2] = gradients(X, Y, W1, b1, W2, b2)   % backpropagation on a batch (Corollary 22.3), mean loss
m = size(X, 1);
[Z1, H, S] = forward(X, W1, b1, W2, b2);
P = softmax_rows(S);
D2 = (P - Y) / m;                               % YOUR CODE 3 (backpropagation): the deltas of the output layer for the MEAN loss, m x K (Corollary 22.3 (a))
assert(isequal(size(D2), size(Y)), 'gradients: D2 must have the size of Y');
D1 = (D2 * W2) .* (Z1 > 0);                               % YOUR CODE 4 (backpropagation): the deltas of the hidden layer, m x N (Corollary 22.3 (b); the ReLU slope is 1 where Z1 > 0, else 0)
assert(isequal(size(D1), size(Z1)), 'gradients: D1 must have the size of Z1');
gW2 = D2' * H; gb2 = sum(D2, 1);                    % YOUR CODE 5 (backpropagation): the gradients of the output layer, K x N and 1 x K (Corollary 22.3 (c))
gW1 = D1' * X; gb1 = sum(D1, 1);                   % YOUR CODE 5 (backpropagation): the gradients of the hidden layer, N x n and 1 x N
assert(isequal(size(gW1), size(W1)) && isequal(size(gb1), size(b1)) && isequal(size(gW2), size(W2)) && isequal(size(gb2), size(b2)), 'gradients: every gradient must have the size of its weight matrix or bias');
end

function pred = predict_net(X, W1, b1, W2, b2)     % class with the largest score; ties -> first
[~, ~, S] = forward(X, W1, b1, W2, b2);
[~, pred] = max(S, [], 2);
end

function A = design(Z)                 % A = [1  Z]: constant column first (Lectures 10-12)
A = [ones(size(Z, 1), 1), Z];
end

function n = count_errors(pred, c)     % number of wrong predictions
n = sum(pred(:) ~= c(:));
end
