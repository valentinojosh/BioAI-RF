# What Gaussian augmentation changed on PneumoniaMNIST

**Josh Valentino** · Independent research

## The question

A classifier trained on clear chest radiographs may behave differently when the images are noisy, blurred, or low in contrast. This study asked whether adding noise and blur during training helps the classifier handle degraded images, and whether its confidence remains reliable when it makes mistakes.

Six models were trained in three matched pairs. One model in each pair learned from original images. The other saw a mix of 50% original images, 25% images with Gaussian noise, and 25% with Gaussian blur. Gaussian noise adds random variation to pixel intensities. Gaussian blur averages nearby pixels with more weight given to the closest ones, softening fine detail. Both models in a pair began from the same weights and saw the same order of training examples. Reduced contrast was excluded from training and introduced during final testing to see how the models handled a type of degradation they had never encountered.

Each of the six models evaluated the same 624 test-image positions under 16 conditions. This produced 59,904 prediction records. A record is one model’s decision about one position under one condition. The same image positions recur throughout the experiment, and the number of unique patients is unknown.

## What improved and what declined

**Balanced accuracy** averages the fraction of pneumonia images correctly identified and the fraction of normal images correctly identified. This gives both classes equal weight. A **percentage point** measures the difference between percentages. Moving from 80% to 77%, for example, is a decline of three percentage points.

| Test condition | Conventional training | Gaussian-augmented training |
| --- | ---: | ---: |
| Original images | 83.66% | 79.67% |
| Gaussian noise, average across severities | 82.87% | 79.25% |
| Gaussian blur, average across severities | 79.77% | 78.09% |
| Reduced contrast, average across severities | 70.79% | 67.95% |

Under blur, balanced accuracy declined by 3.89 percentage points from the conventional models’ own starting score and by 1.58 points from the augmented models’ starting score. The augmented models lost less in all three pairs, and the absolute gap narrowed to 0.43 points at the strongest blur. Their absolute balanced accuracy was still lower on original images and in each family of degraded images.

At the strongest reduced contrast, augmentation improved how well the models ranked pneumonia images above normal images. The area under the receiver operating characteristic curve (AUROC), a measure of this ranking ability, increased from 0.8250 to 0.8790. The fixed classification rule selects the class assigned the higher probability. Under the strongest reduced contrast, it rarely identified normal images correctly. One augmented model classified 622 of 624 positions as pneumonia while still scoring 0.9492 on AUROC. Across all degraded images, errors made with confidence of at least 90% rose from 11.36% to 13.69% of predictions. A model’s ranking and confidence can tell very different stories from its final decisions.

## What the follow-up checks established

Lower accuracy on normal images prompted two checks of the training process. The first reconstructed which training images received transformations and verified the sample order and aggregate counts against the training records. The aim was to find out whether the training process altered a larger share of one class’s images. Among runs that used augmentation, it transformed 49.62% of normal presentations and 49.82% of pneumonia presentations. The shares were nearly the same, even though there were many more pneumonia images in the training set.

The second check compared the training implementation with the original MedMNIST-C Gaussian algorithms. It reproduced their expected behavior and found a difference between the training and test image pipelines. Published benchmark noise was about 67% as strong at the same labeled severity. Equivalently, the training transformation introduced about 49% stronger noise. The benchmark pipeline applies noise to separate color channels and then converts the result to grayscale, which reduces the measured noise. The replay reproduced that reduction. Whether the difference helped or harmed classification remains unknown.

The findings apply to this benchmark and training recipe. The [manuscript](report.md) explains the methods and limitations in full. The [technical report](../../docs/technical-report.md) explains how the framework tracked the data, recovered interrupted training, and verified the results from saved predictions.
