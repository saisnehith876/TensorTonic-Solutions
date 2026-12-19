# Anchor Box Generation — Computer Vision

**Difficulty:** Medium  
**Topic:** Object Detection  
**Concepts:** Bounding Boxes, Feature Grids, Stride, Scale, Aspect Ratio, Anchor Generation

---

## 1. What Is Object Detection?

Object detection is a computer vision task where a model identifies objects in an image and determines their locations.

For example, given an image containing a car, a person, and a dog, the model should identify:

1. What objects are present?
2. Where are those objects located?

Object detection has two primary responsibilities:

- **Classification:** Identifying what the object is (car, person, dog, etc.).
- **Localization:** Identifying where the object is located using bounding box coordinates.

Popular object detection architectures include:

- Faster R-CNN
- SSD (Single Shot MultiBox Detector)
- YOLO

---

## 2. What Is a Bounding Box?

A bounding box is a rectangle drawn around an object to indicate its location in an image.

A bounding box is represented using four coordinates:

```python
[x1, y1, x2, y2]
```

Where:

| Coordinate | Meaning |
|---|---|
| `x1` | Left boundary |
| `y1` | Top boundary |
| `x2` | Right boundary |
| `y2` | Bottom boundary |

### Example

```python
box = [10, 20, 50, 80]
```

This means:

- Left boundary = 10
- Top boundary = 20
- Right boundary = 50
- Bottom boundary = 80

Therefore:

```python
width = 50 - 10  # 40
height = 80 - 20 # 60
```

The bounding box has a width of 40 and a height of 60.

---

## 3. What Exactly Is an Anchor Box?

An **anchor box is a predefined rectangle that acts as an initial guess for an object's location and size.**

Instead of asking a neural network to predict a bounding box completely from scratch, we provide it with several predefined boxes of different sizes and shapes.

The network then learns:

1. Whether an object exists within an anchor.
2. What class the object belongs to.
3. How to adjust the anchor to better fit the actual object.

Think of anchor boxes as starting reference points for object detection.

### Why Were Anchor Boxes Invented?

Consider an image containing:

- A car (wide object).
- A person (tall object).
- A bus (large, wide object).

These objects have different sizes and shapes.

Predicting every bounding box directly from scratch can be challenging.

Anchor boxes simplify the prediction process by providing predefined rectangles with different dimensions.

For example:

| Anchor Type | Shape | Suitable Object |
|---|---|---|
| Wide anchor | Wide and short | Car or bus |
| Tall anchor | Narrow and tall | Person |
| Square anchor | Equal width and height | Square-like objects |

The neural network can select suitable anchors and learn the adjustments needed to match actual objects.

**Important:** Anchor boxes are not the final detected bounding boxes. They are initial references that the network classifies and refines.

---

## 4. Understanding the Two Important Properties

Every anchor box is defined using two important properties:

1. Scale
2. Aspect Ratio

### A. Scale

Scale determines the overall size of an anchor box.

For example:

```python
scales = [32, 64, 128]
```

This provides three different anchor sizes.

- Small scale: Useful for smaller objects.
- Medium scale: Useful for medium-sized objects.
- Large scale: Useful for larger objects.

### B. Aspect Ratio

Aspect ratio determines the shape of the anchor box.

It represents the relationship between the width and height.

Mathematically:

$$
r = \frac{width}{height}
$$

Examples:

| Aspect Ratio | Shape |
|---|---|
| 0.5 | Tall rectangle |
| 1.0 | Square |
| 2.0 | Wide rectangle |

For example:

- Ratio 0.5 means width is smaller than height.
- Ratio 1.0 means width and height are equal.
- Ratio 2.0 means width is twice the height.

By combining different scales and aspect ratios, we can generate anchor boxes for objects with different dimensions.

---

## 5. Understanding the Feature Grid

Before generating anchor boxes, we need to understand the feature grid.

A feature grid is a smaller spatial representation of an image used by an object detection model to determine where predictions should be made.

Consider:

```python
image_size = 8
feature_size = 2
```

The original image is 8 × 8, but the feature grid is only 2 × 2.

Our feature grid contains four cells:

```text
+----------+----------+
|          |          |
|  Cell 0  |  Cell 1  |
|          |          |
+----------+----------+
|          |          |
|  Cell 2  |  Cell 3  |
|          |          |
+----------+----------+
```

Each grid cell will generate anchor boxes around its center.

However, our image size and feature grid size are different.

How do we map the feature grid positions back to the original image coordinates?

We use something called **stride**.

---

## 6. Understanding Stride

Stride represents the spacing between neighboring grid cell centers in the original image coordinate system.

### Formula

$$
stride = \frac{image\_size}{feature\_size}
$$

### Example

Given:

```python
image_size = 8
feature_size = 2
```

Calculate:

$$
stride = \frac{8}{2} = 4
$$

This means neighboring grid cell centers are separated by 4 pixels.

### Why Is Stride Important?

The feature grid is smaller than the original image.

Stride helps us convert grid positions into their corresponding image coordinates.

Without stride, we cannot correctly position the anchor boxes in the original image.

---

## 7. Calculating the Center of Each Grid Cell

Once we calculate the stride, we need to determine the center of every grid cell.

The problem uses the following formulas:

### Horizontal Center

$$
c_x = (j + 0.5) \times stride
$$

### Vertical Center

$$
c_y = (i + 0.5) \times stride
$$

Where:

- `i` = Row index.
- `j` = Column index.
- `stride` = Distance between grid cell centers.
- `cx` = Horizontal center.
- `cy` = Vertical center.

### Why Do We Add 0.5?

Adding 0.5 helps us locate the center of a grid cell instead of its top-left corner.

Consider the first cell:

```text
Left   = 0
Right  = 4
Top    = 0
Bottom = 4
```

Its center is:

$$
c_x = (0 + 0.5) \times 4 = 2
$$

$$
c_y = (0 + 0.5) \times 4 = 2
$$

Therefore:

```python
center = (2, 2)
```

### Calculating All Grid Centers

For:

```python
feature_size = 2
image_size = 8
stride = 4
```

The centers are:

| Row (i) | Column (j) | Center (cx, cy) |
|---|---|---|
| 0 | 0 | (2, 2) |
| 0 | 1 | (6, 2) |
| 1 | 0 | (2, 6) |
| 1 | 1 | (6, 6) |

Notice the order:

1. First row, first column.
2. First row, second column.
3. Second row, first column.
4. Second row, second column.

This is called **row-major order**.

---

## 8. Calculating Anchor Width and Height

Now we know the center of each grid cell.

The next step is calculating the width and height of each anchor box.

We use:

- Scale (`s`)
- Aspect ratio (`r`)

### Formulas

$$
w = s \times \sqrt{r}
$$

$$
h = \frac{s}{\sqrt{r}}
$$

Where:

- `w` = Anchor width.
- `h` = Anchor height.
- `s` = Scale.
- `r` = Aspect ratio.

### Why Do We Use Square Root?

We know:

$$
r = \frac{w}{h}
$$

We also want the scale to represent the geometric mean of width and height:

$$
s = \sqrt{w \times h}
$$

Combining these relationships gives:

$$
w = s\sqrt{r}
$$

$$
h = \frac{s}{\sqrt{r}}
$$

### Example 1: Square Anchor

Given:

```python
scale = 4
aspect_ratio = 1.0
```

**Width:**

$$
w = 4 \times \sqrt{1}
$$

$$
w = 4
$$

**Height:**

$$
h = \frac{4}{\sqrt{1}}
$$

$$
h = 4
$$

Result:

```python
width = 4
height = 4
```

The anchor is a square.

### Example 2: Wide Anchor

Given:

```python
scale = 4
aspect_ratio = 2.0
```

**Width:**

$$
w = 4 \times \sqrt{2}
$$

$$
w \approx 5.657
$$

**Height:**

$$
h = \frac{4}{\sqrt{2}}
$$

$$
h \approx 2.828
$$

The anchor becomes wider and shorter.

### Example 3: Tall Anchor

Given:

```python
scale = 4
aspect_ratio = 0.5
```

**Width:**

$$
w = s \times \sqrt{r}
$$

Substituting the values:

$$
w = 4 \times \sqrt{0.5}
$$

$$
w \approx 2.828
$$

**Height:**

$$
h = \frac{s}{\sqrt{r}}
$$

Substituting the values:

$$
h = \frac{4}{\sqrt{0.5}}
$$

$$
h \approx 5.657
$$

**Result:**

- Width ≈ 2.828
- Height ≈ 5.657

Since the width is smaller than the height, the anchor becomes **narrower and taller**.

### Important Observation

Changing the aspect ratio changes the shape of the anchor but keeps its area constant for a fixed scale.

$$
w \times h = s^2
$$

---

## 9. Converting Center, Width and Height into Bounding Box Coordinates

We currently have:

- Center: `(cx, cy)`
- Width: `w`
- Height: `h`

But the required output format is:

```python
[x1, y1, x2, y2]
```

To convert the center-based representation into corner coordinates, we use:

$$
x_1 = c_x - \frac{w}{2}
$$

$$
y_1 = c_y - \frac{h}{2}
$$

$$
x_2 = c_x + \frac{w}{2}
$$

$$
y_2 = c_y + \frac{h}{2}
$$

### Why Does This Work?

The center is halfway between the left and right boundaries.

Similarly, the center is halfway between the top and bottom boundaries.

Therefore:

- Subtract half the width to get the left boundary.
- Subtract half the height to get the top boundary.
- Add half the width to get the right boundary.
- Add half the height to get the bottom boundary.

### Example

Given:

```python
cx = 4
cy = 4

w = 4
h = 4
```

Calculate:

```python
x1 = 4 - 4/2  # 2
y1 = 4 - 4/2  # 2

x2 = 4 + 4/2  # 6
y2 = 4 + 4/2  # 6
```

Final anchor:

```python
[2.0, 2.0, 6.0, 6.0]
```

---

## 10. Understanding the Iteration Order

This is an important part of the coding problem.

Suppose:

```python
feature_size = 2
scales = [2, 4]
aspect_ratios = [0.5, 1.0]
```

At every grid cell, we generate:

$$
2\ scales \times 2\ aspect\ ratios = 4\ anchors
$$

Our grid contains:

$$
2 \times 2 = 4\ cells
$$

Therefore:

$$
Total\ Anchors = 4 \times 4 = 16
$$

### Required Iteration Order

The problem specifically requires:

1. Iterate through grid rows (`i`).
2. Iterate through grid columns (`j`).
3. Iterate through scales (`s`).
4. Iterate through aspect ratios (`r`).

This translates into four nested loops:

```python
for i in range(feature_size):

    for j in range(feature_size):

        for s in scales:

            for r in aspect_ratios:

                # Generate anchor box
```

**Important:** Changing the loop order can produce the correct anchor boxes in the wrong sequence, resulting in failed test cases.

---

## 11. Complete Dry Run

Let's solve the second example from the problem.

### Input

```python
feature_size = 2
image_size = 8

scales = [2]
aspect_ratios = [1.0]
```

### Step 1: Calculate Stride

$$
stride = \frac{8}{2} = 4
$$

### Step 2: Calculate Width and Height

$$
w = 2 \times \sqrt{1} = 2
$$

$$
h = \frac{2}{\sqrt{1}} = 2
$$

### Step 3: Calculate Grid Centers

| Cell | Center |
|---|---|
| (0, 0) | (2, 2) |
| (0, 1) | (6, 2) |
| (1, 0) | (2, 6) |
| (1, 1) | (6, 6) |

### Step 4: Generate Bounding Boxes

**First cell: Center (2, 2)**

```python
[
    2 - 1,
    2 - 1,
    2 + 1,
    2 + 1
]
```

Result:

```python
[1.0, 1.0, 3.0, 3.0]
```

**Second cell: Center (6, 2)**

```python
[5.0, 1.0, 7.0, 3.0]
```

**Third cell: Center (2, 6)**

```python
[1.0, 5.0, 3.0, 7.0]
```

**Fourth cell: Center (6, 6)**

```python
[5.0, 5.0, 7.0, 7.0]
```

### Final Output

```python
[
    [1.0, 1.0, 3.0, 3.0],
    [5.0, 1.0, 7.0, 3.0],
    [1.0, 5.0, 3.0, 7.0],
    [5.0, 5.0, 7.0, 7.0]
]
```

This matches the expected output.

---

## 12. Python Implementation

```python
import math

def generate_anchors(feature_size, image_size, scales, aspect_ratios):

    # Calculate distance between grid cell centers
    stride = image_size / feature_size

    # Store all generated anchor boxes
    anchors = []

    # Iterate through grid rows
    for i in range(feature_size):

        # Iterate through grid columns
        for j in range(feature_size):

            # Calculate center of the grid cell
            cx = (j + 0.5) * stride
            cy = (i + 0.5) * stride

            # Iterate through scales
            for s in scales:

                # Iterate through aspect ratios
                for r in aspect_ratios:

                    # Calculate anchor width and height
                    w = s * math.sqrt(r)
                    h = s / math.sqrt(r)

                    # Convert center-based coordinates
                    # into corner-based coordinates

                    x1 = cx - w / 2
                    y1 = cy - h / 2

                    x2 = cx + w / 2
                    y2 = cy + h / 2

                    # Append anchor to the result
                    anchors.append([
                        float(x1),
                        float(y1),
                        float(x2),
                        float(y2)
                    ])

    return anchors
```

### Testing the Implementation

```python
feature_size = 2
image_size = 8

scales = [2]
aspect_ratios = [1.0]

result = generate_anchors(
    feature_size,
    image_size,
    scales,
    aspect_ratios
)

print(result)
```

Output:

```python
[
    [1.0, 1.0, 3.0, 3.0],
    [5.0, 1.0, 7.0, 3.0],
    [1.0, 5.0, 3.0, 7.0],
    [5.0, 5.0, 7.0, 7.0]
]
```

---

## 13. Understanding Each Part of the Code

| Code | Purpose |
|---|---|
| `stride = image_size / feature_size` | Calculates spacing between grid cells |
| `anchors = []` | Creates an empty list to store boxes |
| `for i in range(feature_size)` | Iterates through rows |
| `for j in range(feature_size)` | Iterates through columns |
| `cx` | Calculates horizontal center |
| `cy` | Calculates vertical center |
| `for s in scales` | Iterates through anchor scales |
| `for r in aspect_ratios` | Iterates through anchor shapes |
| `math.sqrt(r)` | Calculates square root of aspect ratio |
| `anchors.append()` | Stores the generated bounding box |

---

## 14. Number of Anchors Generated

The total number of anchor boxes depends on:

- Feature grid size.
- Number of scales.
- Number of aspect ratios.

### Formula

$$
Total = F^2 \times S \times R
$$

Where:

- `F` = Feature grid size.
- `S` = Number of scales.
- `R` = Number of aspect ratios.

### Example

```python
feature_size = 3

scales = [32, 64]
aspect_ratios = [0.5, 1.0, 2.0]
```

Number of grid cells:

$$
3 \times 3 = 9
$$

Anchors per cell:

$$
2 \times 3 = 6
$$

Total anchors:

$$
9 \times 6 = 54
$$

Therefore, the algorithm generates 54 anchor boxes.

---

## 15. Time and Space Complexity

Let:

- `F` = Feature grid size.
- `S` = Number of scales.
- `R` = Number of aspect ratios.

### Time Complexity

$$
O(F^2 \times S \times R)
$$

**Explanation:**

There are four nested loops:

1. Feature grid rows.
2. Feature grid columns.
3. Scales.
4. Aspect ratios.

Each combination generates one anchor box.

Therefore, the total number of operations grows with:

$$
F^2 \times S \times R
$$

### Space Complexity

$$
O(F^2 \times S \times R)
$$

**Explanation:**

We store every generated anchor box in the output list.

Each anchor contains four coordinates, but the constant factor is ignored in Big-O notation.

---

## 16. What Happens After Anchor Generation in Real Object Detection?

Anchor generation is only one part of an object detection pipeline.

In architectures such as Faster R-CNN and SSD, anchors are used as reference boxes for predicting objects.

The general workflow is:

```text
Input Image
    |
    v
CNN Feature Extraction
    |
    v
Feature Grid
    |
    v
Anchor Box Generation
    |
    v
Classification + Bounding Box Regression
    |
    v
Confidence Filtering
    |
    v
Non-Maximum Suppression (NMS)
    |
    v
Final Detected Objects
```

### Classification

The model predicts whether an anchor contains an object and, depending on the architecture, which class it belongs to.

### Bounding Box Regression

The model predicts adjustments to the anchor's original coordinates.

This allows the anchor to move and change size to better match the actual object.

### Non-Maximum Suppression (NMS)

Multiple anchors may detect the same object.

NMS removes overlapping duplicate predictions while retaining the stronger detection.

**Important distinction:**

- Faster R-CNN uses a Region Proposal Network (RPN) to score and refine anchors before the subsequent detection stages.
- SSD predicts class scores and bounding box adjustments using its detection heads.

---

## 17. Common Interview Questions

### Q1. What is an anchor box?

An anchor box is a predefined bounding box used as an initial reference for object detection. The model learns to classify and refine these boxes rather than predicting every bounding box from scratch.

### Q2. Why do we need anchor boxes?

Objects have different sizes and shapes. Anchor boxes provide predefined geometric references, making it easier for the network to predict object locations and refine bounding boxes.

### Q3. What is the purpose of stride?

Stride determines the spacing between neighboring feature-grid cell centers in the original image coordinate system.

$$
stride = \frac{image\_size}{feature\_size}
$$

### Q4. Why do we add 0.5 when calculating grid centers?

We add 0.5 to locate the center of each grid cell rather than its top-left corner.

### Q5. What is the difference between scale and aspect ratio?

- Scale controls the overall size of an anchor box.
- Aspect ratio controls its shape by determining the relationship between width and height.

### Q6. Why do we use square root in the width and height formulas?

We want the geometric mean of the anchor width and height to equal the scale.

$$
w = s\sqrt{r}
$$

$$
h = \frac{s}{\sqrt{r}}
$$

### Q7. Are anchor boxes the final bounding boxes?

No. Anchor boxes are initial references. The model predicts adjustments to produce final bounding boxes.

### Q8. What is row-major order?

Row-major order means processing all columns of one row before moving to the next row.

```text
(0,0) -> (0,1) -> (1,0) -> (1,1)
```

### Q9. What is the total number of anchors generated?

$$
Total = F^2 \times S \times R
$$

### Q10. What happens if we increase the number of aspect ratios?

More anchor shapes are generated at every grid location, increasing the total number of anchors.

---

## 18. Key Formulas — Quick Revision

| Concept | Formula |
|---|---|
| Stride | `$image_size / feature_size$` |
| Horizontal center | `$(j + 0.5) × stride$` |
| Vertical center | `$(i + 0.5) × stride$` |
| Anchor width | `$s × √r$` |
| Anchor height | `$s / √r$` |
| Left coordinate | `$cx - w/2$` |
| Top coordinate | `$cy - h/2$` |
| Right coordinate | `$cx + w/2$` |
| Bottom coordinate | `$cy + h/2$` |
| Total anchors | `$F² × S × R$` |

---

## 19. Final Takeaways

Before implementing anchor box generation, make sure you understand these five concepts:

1. **Feature Grid:** Determines the positions where anchors are generated.
2. **Stride:** Converts feature-grid positions into image coordinates.
3. **Center Coordinates:** Identify the center of each grid cell using the 0.5 offset.
4. **Scale and Aspect Ratio:** Determine the size and shape of each anchor.
5. **Bounding Box Coordinates:** Convert center, width and height into `[x1, y1, x2, y2]`.

Once these concepts are clear, anchor box generation becomes a straightforward nested-loop implementation.

### Core Idea to Remember

**Generate grid centers → Calculate anchor dimensions → Convert to corner coordinates → Store all anchors.**

---

**Topic:** Computer Vision — Object Detection  
**Problem:** Anchor Box Generation  
**Difficulty:** Medium
