%% MATH 3710 -- Project 1 (digits 5-9): STARTER.
%  Fill in every line marked  YOUR CODE  (there are 13 of them; search for the words YOUR CODE).
%  Everything else is given and is the same as in run_practice.m.  The checks (assert)
%  stop the script with a message as long as a line is still missing or wrong.
%  Open this file in MATLAB and press Run (keep the folders of the package together).  It reads
%  ../data/optdigits.csv, writes ../report/answers.tex and saves every figure there under the file name that
%  the report template expects (the practice program writes to ../practice_report/).
%  For the November 17 checkpoint set CHECKPOINT = true: the program then stops after Q2.
%
%  Sections Q1-Q7 follow the handout.  Every numbered answer is appended to the
%  list R with addans(R, 'id', value) and written to answers.tex at the end.

clear; close all;

% ---------------------------------------------------------------- settings
DIGITS     = [5 6 7 8 9];              % Project 1 (the practice project used [0 1 2 3 4])
START_ROWS = [238 1337 701 858 1168];  % k-means start (training rows) -- given in the handout
MU_GRID    = [0.01 0.1 1 10 100 1000]; % ridge parameters (Q3)
K_LIST     = [2 10 40];                % numbers of PCA coordinates (Q4, Q5)
DO_PART_B  = false;                    % set true when you do the bonus part
CHECKPOINT = false;                    % set true to stop after Q2 and write what exists (for the November 17 checkpoint)
here = fileparts(mfilename('fullpath')); if isempty(here), here = pwd; end
root = fullfile(here, '..');                        % the unzipped package: code/, data/, practice_report/, report/
if ~isfolder(fullfile(root, 'data')), root = here; end   % the .m files were copied alone: data and output next to them
DATA = fullfile(root, 'data', 'optdigits.csv');
if ~isfile(DATA), DATA = fullfile(here, 'optdigits.csv'); end   % ... or optdigits.csv right next to the .m files
OUT  = fullfile(root, 'report');  if ~exist(OUT, 'dir'), mkdir(OUT); end
fig  = @(name) fullfile(OUT, name);
R = cell(0, 2);                        % the list of answers

%% ================================================================ Q1  data
D = load_digits(DATA, DIGITS);
Xtr = D.Xtr;  ytr = D.ytr;  ctr = D.ctr;
Xval = D.Xval; yval = D.yval; cval = D.cval;
Xte = D.Xte;  yte = D.yte;  cte = D.cte;
ntr = numel(ytr); nval = numel(yval); nte = numel(yte);
K = numel(DIGITS);                     % number of classes (5)

R = addans(R, 'Q1.ntr', ntr); R = addans(R, 'Q1.nval', nval); R = addans(R, 'Q1.nte', nte);
for j = 1:K                            % images of each class in each set
    R = addans(R, sprintf('Q1.d%d', j), DIGITS(j));   % the digit itself (used as a table label)
    R = addans(R, sprintf('Q1.ctr%d', j),  sum(ctr == j));
    R = addans(R, sprintf('Q1.cval%d', j), sum(cval == j));
    R = addans(R, sprintf('Q1.cte%d', j),  sum(cte == j));
end
R = addans(R, 'Q1.nzero', sum(max(Xtr, [], 1) == 0));   % pixels that are 0 in every training image
R = addans(R, 'Q1.meanpix', mean(Xtr(:)));               % mean of all training pixel values

mu = mean(Xtr, 1);                     % the mean image (1 x 64), training set only
Ztr = Xtr - mu;  Zval = Xval - mu;  Zte = Xte - mu;      % centered data (Lecture 13)
first = zeros(1, K); means = zeros(K, 64);
for j = 1:K
    first(j) = find(ytr == DIGITS(j), 1);                % first training image of each digit
    means(j, :) = mean(Xtr(ytr == DIGITS(j), :), 1);      % mean image of each digit
end
titles = [arrayfun(@(d) sprintf('digit %d', d), DIGITS, 'UniformOutput', false), ...
          arrayfun(@(d) sprintf('mean of %ds', d), DIGITS, 'UniformOutput', false)];
show_digits([Xtr(first, :); means], titles, fig('fig_Q1_samples.png'), K);

%% ================================================================ Q2  least squares classifier (Lecture 12)
Atr = design(Ztr); Aval = design(Zval); Ate = design(Zte);   % A = [1  Z]: constant column first
Y = eye(K);
Y = Y(ctr,:);
% YOUR CODE (Q2): the ntr x K label matrix -- row i has a 1 in column ctr(i), zeros elsewhere (Lecture 12)
assert(~isempty(Y) && isequal(size(Y), [ntr K]) && all(sum(Y, 2) == 1), 'Y must be ntr x K with exactly one 1 per row');

W = pinv(Atr) * Y;                               % YOUR CODE (Q2): W = A^+ Y, the least-squares weights (Lecture 12)
assert(~isempty(W) && isequal(size(W), [size(Atr, 2) K]), 'W must be 65 x 5');

R = addans(R, 'Q2.errtr',  count_errors(predict_class(Atr, W), ctr));
R = addans(R, 'Q2.errval', count_errors(predict_class(Aval, W), cval));
R = addans(R, 'Q2.errte',  count_errors(predict_class(Ate, W), cte));
R = addans(R, 'Q2.pctte',  100 * R{end, 2} / nte);
R = addans(R, 'Q2.pcttr',  100 * R{strcmp(R(:, 1), 'Q2.errtr'), 2} / ntr);
R = addans(R, 'Q2.pctval', 100 * R{strcmp(R(:, 1), 'Q2.errval'), 2} / nval);
% baseline: always predict the most frequent training class (ties -> the first digit in DIGITS)
counts = sum(ctr(:) == (1:K), 1);
[~, base] = max(counts);
R = addans(R, 'Q2.base', DIGITS(base));
R = addans(R, 'Q2.base_errte', sum(cte ~= base));
R = addans(R, 'Q2.base_pctte', 100 * sum(cte ~= base) / nte);
pred_te = predict_class(Ate, W);
for i = 1:K                            % confusion matrix on the test set: rows = true, columns = predicted
    for j = 1:K
        R = addans(R, sprintf('Q2.c%d%d', i, j), sum(cte == i & pred_te == j));
    end
end

if CHECKPOINT                          % checkpoint: write the answers of Q1-Q2 and stop here
    write_answers(R, fullfile(OUT, 'answers.tex'));
    fprintf('CHECKPOINT: %d answers of Q1-Q2 written to %s; set CHECKPOINT = false to run everything.\n', size(R, 1), fullfile(OUT, 'answers.tex'));
    return
end

%% ================================================================ Q3  ridge (Lectures 10-11)
E = eye(size(Atr, 2)); E(1, 1) = 0;    % penalty matrix: the constant column is not penalized

val_err = zeros(size(MU_GRID)); tr_err = val_err; normB = val_err;
for q = 1:numel(MU_GRID)
    Wm = ridge_fit(Atr, Y, MU_GRID(q), E);
    tr_err(q)  = count_errors(predict_class(Atr, Wm), ctr);
    val_err(q) = count_errors(predict_class(Aval, Wm), cval);
    normB(q)   = norm(Wm(2:end, :), 'fro');
    R = addans(R, sprintf('Q3.tr%d', q), tr_err(q));
    R = addans(R, sprintf('Q3.val%d', q), val_err(q));
    R = addans(R, sprintf('Q3.normB%d', q), normB(q));
end
[~, istar] = min(val_err);             % smallest validation error; ties -> smaller mu
mustar = MU_GRID(istar);
Wstar = ridge_fit(Atr, Y, mustar, E);
R = addans(R, 'Q3.mustar', mustar);
R = addans(R, 'Q3.errtr',  count_errors(predict_class(Atr, Wstar), ctr));
R = addans(R, 'Q3.errval', count_errors(predict_class(Aval, Wstar), cval));
R = addans(R, 'Q3.errte',  count_errors(predict_class(Ate, Wstar), cte));
R = addans(R, 'Q3.pctte',  100 * R{end, 2} / nte);
R = addans(R, 'Q3.ndiff', sum(predict_class(Ate, Wstar) ~= pred_te));   % test predictions changed by ridge, relative to Q2

f3 = figure('Visible', 'off', 'Color', 'w', 'Position', [100 100 620 400]);
semilogx(MU_GRID, tr_err, '-o', MU_GRID, val_err, '-o', 'LineWidth', 1.2);
set(gca, 'XTick', MU_GRID); grid on;
xlabel('ridge parameter \mu'); ylabel('number of errors');
legend({'training errors', 'validation errors'}, 'Location', 'northwest');
title(sprintf('Q3: ridge;  \\mu^* = %g', mustar), 'FontWeight', 'normal');
print(f3, '-dpng', '-r150', fig('fig_Q3_ridge.png')); close(f3);

%% ================================================================ Q4  PCA (Lecture 13)
[U, S, V] = svd(Ztr, 'econ');               % YOUR CODE (Q4): the economy-size SVD of Ztr, Ztr = U S V' (Lecture 7)
s = diag(S);
assert(~isempty(V) && isequal(size(V), [64 64]) && norm(V' * V - eye(64), 'fro') < 1e-8, 'V must be 64 x 64 with orthonormal columns');
total = sum(s.^2);                     % = ||Ztr||_F^2
for k = K_LIST
    Vk = V(:, 1:k);
    R = addans(R, sprintf('Q4.f%d', k), sum(s(1:k).^2) / total);              % fraction of variance kept
    R = addans(R, sprintf('Q4.fpct%d', k), 100 * sum(s(1:k).^2) / total);
    Zk = Ztr * Vk * Vk';                                                                  % YOUR CODE (Q4): the rank-k reconstruction of Ztr from its first k PCA coordinates (Lecture 13)
    assert(isequal(size(Zk), size(Ztr)), 'Zk must have the size of Ztr');
    assert(abs(norm(Ztr - Zk, 'fro')^2 - sum(s(k+1:end).^2)) < 1e-6 * total, 'Eckart-Young: the error must equal the tail of the singular values');
    R = addans(R, sprintf('Q4.e%d', k), norm(Ztr - Zk, 'fro')^2 / total);     % relative error = 1 - f_k (Eckart-Young)
end
R = addans(R, 'Q4.sigma1', s(1));
test_first = zeros(1, K);
for j = 1:K, test_first(j) = find(yte == DIGITS(j), 1); end                  % the five test images used in Q4 and Part B
imgs = Xte(test_first, :); titles = arrayfun(@(i) sprintf('test #%d: %d', i, yte(i)), test_first, 'UniformOutput', false);
for k = K_LIST
    Vk = V(:, 1:k);
    imgs = [imgs; mu + Zte(test_first, :) * Vk * Vk'];                         %#ok<AGROW>
    titles = [titles, repmat({sprintf('k = %d', k)}, 1, K)];                   %#ok<AGROW>
end
show_digits(imgs, titles, fig('fig_Q4_recon.png'), K, 'Q4: test images and their reconstructions from k PCA coordinates');

T2 = Ztr * V(:, 1:2);                  % scores in the first two directions
f4 = figure('Visible', 'off', 'Color', 'w', 'Position', [100 100 620 500]); hold on;
for j = 1:K
    scatter(T2(ytr == DIGITS(j), 1), T2(ytr == DIGITS(j), 2), 8, 'filled', 'DisplayName', sprintf('digit %d', DIGITS(j)));
end
grid on; xlabel('first PCA coordinate  t_1'); ylabel('second PCA coordinate  t_2');
legend('Location', 'best'); title('Q4: training images in the first two PCA coordinates', 'FontWeight', 'normal');
print(f4, '-dpng', '-r150', fig('fig_Q4_scores.png')); close(f4);

%% ================================================================ Q5  classification in k PCA coordinates (Lectures 12-13)
pca_val = zeros(size(K_LIST)); pca_te = pca_val;
for q = 1:numel(K_LIST)
    k = K_LIST(q); Vk = V(:, 1:k);
   
    Ak_tr  = [ones(ntr, 1), Ztr * Vk];
    Ak_val = [ones(nval, 1), Zval * Vk];
    Ak_te  = [ones(nte, 1), Zte * Vk];
                                      % YOUR CODE (Q5): design matrices [1 T] from the first k PCA coordinates T = Z*Vk
    assert(isequal(size(Ak_tr), [ntr k+1]) && isequal(size(Ak_val), [nval k+1]) && isequal(size(Ak_te), [nte k+1]), 'the design matrices in Q5 must have k+1 columns');
    Wk = pinv(Ak_tr) * Y;
    pca_val(q) = count_errors(predict_class(Ak_val, Wk), cval);
    pca_te(q)  = count_errors(predict_class(Ak_te, Wk), cte);
    R = addans(R, sprintf('Q5.val%d', k), pca_val(q));
    R = addans(R, sprintf('Q5.te%d', k), pca_te(q));
    R = addans(R, sprintf('Q5.pctte%d', k), 100 * pca_te(q) / nte);
end
% rule: the smallest k whose validation error rate is within 2 percentage points of the 64-pixel least-squares model
errval64 = R{strcmp(R(:, 1), 'Q2.errval'), 2};
kstar = 64;
for q = 1:numel(K_LIST)
    if pca_val(q) / nval <= errval64 / nval + 0.02, kstar = K_LIST(q); break; end
end
R = addans(R, 'Q5.kstar', kstar);

errte64 = R{strcmp(R(:, 1), 'Q2.errte'), 2};  errte_ridge = R{strcmp(R(:, 1), 'Q3.errte'), 2};
f5 = figure('Visible', 'off', 'Color', 'w', 'Position', [100 100 620 400]);
semilogx(K_LIST, 100 * pca_val / nval, '-o', K_LIST, 100 * pca_te / nte, '-o', 'LineWidth', 1.2); hold on;
semilogx([K_LIST(1) K_LIST(end)], 100 * errte64 / nte * [1 1], '--', 'Color', [0.5 0.5 0.5]);
semilogx([K_LIST(1) K_LIST(end)], 100 * errte_ridge / nte * [1 1], ':', 'Color', [0.5 0.5 0.5], 'LineWidth', 1.2);
set(gca, 'XTick', K_LIST); grid on;
xlabel('number of PCA coordinates k'); ylabel('error rate, %');
legend({'validation error, %', 'test error, %', sprintf('64 pixels, least squares: test %.2f%%', 100 * errte64 / nte), ...
        sprintf('64 pixels, ridge \\mu^* = %g: test %.2f%%', mustar, 100 * errte_ridge / nte)}, 'Location', 'northeast');
title('Q5: recognition after compression', 'FontWeight', 'normal');
print(f5, '-dpng', '-r150', fig('fig_Q5_errors.png')); close(f5);

%% ================================================================ Q6  k-means (Lecture 14)
M = Ztr(START_ROWS, :);                % k x 64: the five starting representatives
c_prev = [];
for it = 1:100                         % at most 100 iterations
    % --- assignment step (Propositions 14.6-14.7): squared distances to the representatives
    Dist = sum(Ztr.^2, 2) + sum(M.^2, 2)' - Ztr* 2 * M';                         % YOUR CODE (Q6): ntr x K matrix of squared distances ||z_i - m_j||^2 (Proposition 14.7)
    assert(isequal(size(Dist), [ntr K]), 'Dist must be ntr x K');
    [~, c] = min(Dist, [], 2);                            % YOUR CODE (Q6): for every image, the index of the nearest representative (Proposition 14.6)
    assert(numel(c) == ntr && all(c >= 1 & c <= K), 'c must contain one cluster index (1..K) per image');
    if ~isempty(c_prev) && isequal(c, c_prev)
        break;                         % nothing changed: stop
    end
    c_prev = c;
    % --- update step (Theorem 14.3): every non-empty cluster is replaced by its mean
    for j = 1:K
        if any(c == j)
            M(j, :) = mean(Ztr(c == j, :), 1);        % YOUR CODE (Q6): replace representative j by the mean of the images in cluster j (Theorem 14.3)
        end
    end
end
iters = it;
G = double(c(:) == (1:K));             % indicator matrix
Eclust = norm(Ztr - G * M, 'fro')^2;   % clustering error E(G)
R = addans(R, 'Q6.E', Eclust); R = addans(R, 'Q6.iters', iters);
GtY = G' * Y;                          % clusters x true classes
for i = 1:K
    R = addans(R, sprintf('Q6.size%d', i), sum(c == i));
    for j = 1:K
        R = addans(R, sprintf('Q6.g%d%d', i, j), GtY(i, j));
    end
end
bound = sum(s(K:end).^2);              % Theorem 14.10: E(G) >= sigma_5^2 + ... + sigma_64^2
R = addans(R, 'Q6.bound', bound);
R = addans(R, 'Q6.E_ge_bound', Eclust >= bound);
Elabels = norm(Ztr - Y * ((Y' * Y) \ (Y' * Ztr)), 'fro')^2;   % the error of the five TRUE digit groups as clusters (Theorem 14.3 with G = Y)
R = addans(R, 'Q6.Elabels', Elabels);
assert(Eclust >= bound - 1e-6, 'Theorem 14.10 is violated: check the k-means loop');
titles = cell(1, K);
for i = 1:K
    [~, jm] = max(GtY(i, :));
    titles{i} = sprintf('cluster %d\n%d images, mostly %d', i, sum(c == i), DIGITS(jm));
end
show_digits(mu + M, titles, fig('fig_Q6_means.png'), K, sprintf('Q6: the five cluster means after %d iterations', iters));

%% ================================================================ Q7  results
pred_te_star = predict_class(Ate, Wstar);
pred_digit = DIGITS(pred_te_star); pred_digit = pred_digit(:);
shown = show_errors(Xte, yte, pred_digit, fig('fig_Q7_errors.png'), 6);
for q = 1:numel(shown)
    R = addans(R, sprintf('Q7.err%d_index', q), shown(q));                   % test row numbers of the shown images
end

%% ================================================================ Part B (bonus)  images with holes (Lectures 15-16)
if DO_PART_B
    mask = minstd_mask(nte, 64, 20261108); % 1 = known pixel, 0 = hidden pixel
    hidden = (mask == 0);
    Yc = Zte; Yc(hidden) = 0;              % start: hidden pixels = 0 (= the mean image, since Zte is centered)
    rank_ = 10;
    for t = 1:30
        [Ub, Sb, Vb] = svd(Yc, 'econ');
        Yr = [];                                                         % YOUR CODE (Part B): the best rank-10 approximation of Yc from its SVD (Theorem 8.12)
        assert(isequal(size(Yr), size(Yc)), 'Yr must have the size of Yc');
        Yc = Zte; Yc(hidden) = Yr(hidden); % keep the known pixels, fill the holes from the approximation
    end
    R = addans(R, 'B.rms10',   sqrt(mean((Yc(hidden) - Zte(hidden)).^2)));
    R = addans(R, 'B.rmsbase', sqrt(mean(Zte(hidden).^2)));                       % filling the holes with the mean image
    R = addans(R, 'B.nhidden', sum(hidden(:)));
    Xh = Xte(test_first, :); Xh(hidden(test_first, :)) = 0.5;
    imgs = [Xte(test_first, :); Xh; mu + Yc(test_first, :)];
    titles = [arrayfun(@(i) sprintf('test #%d: %d', i, yte(i)), test_first, 'UniformOutput', false), ...
              repmat({'with holes'}, 1, K), repmat({'completed, rank 10'}, 1, K)];
    show_digits(imgs, titles, fig('fig_B_holes.png'), K, 'Part B: half of the pixels hidden and completed by repeated SVD');
end

%% ================================================================ write everything
write_answers(R, fullfile(OUT, 'answers.tex'));
fprintf('digits %s: %d answers written to %s\n', mat2str(DIGITS), size(R, 1), fullfile(OUT, 'answers.tex'));
for id = {'Q1.ntr', 'Q1.nval', 'Q1.nte', 'Q1.nzero', 'Q2.errte', 'Q2.base_errte', 'Q3.mustar', 'Q3.errte', ...
          'Q5.te2', 'Q5.te10', 'Q5.te40', 'Q5.kstar', 'Q6.E', 'Q6.iters', 'Q6.bound', 'B.rms10', 'B.rmsbase'}
    hit = strcmp(R(:, 1), id{1});
    if any(hit), fprintf('  %-14s %g\n', id{1}, R{hit, 2}); end
end

%% ================================================================ local functions
function A = design(Z)                 % A = [1  Z]: constant column first (Lectures 10-12)
A = [ones(size(Z, 1), 1), Z];
end

function pred = predict_class(A, W)    % class with the largest score; ties -> first
[~, pred] = max(A * W, [], 2);                          % YOUR CODE (Q2): for every row of A*W, the column with the largest score (ties -> first)
assert(numel(pred) == size(A, 1), 'predict_class must return one class per row of A');
end

function n = count_errors(pred, c)     % number of wrong predictions
n = sum(pred(:) ~= c(:));
end

function Wm = ridge_fit(A, Y, mu_, E)  % min ||AW - Y||_F^2 + mu ||EW||_F^2 via the augmented matrix (Lecture 11)
Aaug = [A; sqrt(mu_) * E];                             % YOUR CODE (Q3): the augmented matrix [A; sqrt(mu) E]
Yaug = [Y; zeros(size(E, 1), size(Y, 2))];                             % YOUR CODE (Q3): the augmented right-hand side [Y; zeros]
Wm = Aaug \ Yaug;                               % YOUR CODE (Q3): the least-squares solution of Aaug * Wm = Yaug
assert(~isempty(Wm) && norm(Aaug' * (Aaug * Wm - Yaug), 'fro') < 1e-6 * norm(Aaug' * Yaug, 'fro'), 'ridge: the normal equations of the augmented system do not hold');
end
