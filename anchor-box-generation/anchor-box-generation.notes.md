# **Anchor Box Generation — From Absolute Basics to Deep Understanding**

Before writing a single line of Python, let's understand **what an anchor box is, why object detection needs it, and how the entire process works.**

I'll build this from the basics, assuming you are learning object detection for the first time.
# **1. First, what is object detection?**

Imagine you give a computer this image:

[What is Computer Vision (CV)? | BasicAI Wiki](https://images.openai.com/static-rsc-4/DPNr9Bnm3bxuJwI4XQfK-4cePHAMs3j8mEinlrGcwe_5hdXcxn0Jt2Rego7e9MBwPVH_Ecenb6YPTTPDoythAoQFpnG806O0ME7tfQGjT5sB5978oxbZ34DRRRm4OZoQvwhmFp155Id3tU3wk8Z22dL_2SyQe3fFH4RDEr8tj04?purpose=inline)

[basic.ai](http://basic.ai)

You want the computer to identify:

1. What objects are present?
2. Where exactly are those objects located?

For example:

Object

Location

Car

x1=50, y1=100, x2=200, y2=250

Person

x1=220, y1=80, x2=280, y2=300

Dog

x1=300, y1=180, x2=400, y2=280

This is called **object detection**.

Object detection has two major responsibilities:

- **Classification:** What is the object? (Car, person, dog, etc.)
- **Localization:** Where is the object? (Its bounding box coordinates.)
## **2. What is a bounding box?**

A bounding box is simply a rectangle drawn around an object.

[A Guide to Bounding Box Formats](https://images.openai.com/static-rsc-4/pKxWVR9M2rlYp5UWOZHaTk3zrVHmOi4VHtfYQJ8gP5HHRtN-M01iSliH4jpQGCbF1fNy9vdGWa-29yVRt7a5wL8TtiFKiL4nWF6xspgGcOD3dfiT3wgwZNzMWqfCz79nMiWM-LjgOmKG0hTnQS17YpQa9__wG6w9U5qPMPcP76g?purpose=inline)

[dragoneye.ai](http://dragoneye.ai)

We represent a bounding box using four coordinates:

\[ [x_1,y_1,x_2,y_2] \]

Where:

- \(x_1\): Left boundary
- \(y_1\): Top boundary
- \(x_2\): Right boundary
- \(y_2\): Bottom boundary

For example:

\[ [10,20,50,80] \]

This means:

- Start at x = 10, y = 20.
- End at x = 50, y = 80.

Therefore:

\[ Width = 50-10=40 \]

\[ Height = 80-20=60 \]

So far, straightforward.

But here's the interesting question.

**How does a neural network know where to draw these bounding boxes?**

This is where anchor boxes come into the picture.
# **3. What exactly is an anchor box?**

An **anchor box is a predefined rectangle that acts as an initial guess for the location and size of an object.**

Think of it as giving the object detection model a collection of possible rectangles before it starts detecting objects.

Instead of asking the neural network:

"Find a rectangle from scratch."

We give it several predefined rectangles and ask:

"Does an object exist inside this rectangle? If yes, what is it, and how should I adjust this rectangle to fit the object better?"

That's the basic idea behind anchor boxes.

[Understanding Fast R-CNN and Faster R-CNN for Object Detection. | by Aakarsh Yelisetty | TDS Archive | Medium](https://images.openai.com/static-rsc-4/VD9rdZ1FHJQuSR75fMu-uNyG-FwCQM7PKrasayuAM3MeLOU2dRKde30sVBqkYmYBug0oRJHlfmrOer-4cxATzHFKKlLIn5hOiJmu_vXV8kcTG4MOx12dNTXircqZUYAlmH8njIBXJZltOyIXTN4-wL98B-g0CMG-uqoAGcAnsxI?purpose=inline)

[medium.com](http://medium.com)

Notice that multiple rectangles can have:

- Different widths.
- Different heights.
- Different aspect ratios.

All these rectangles are anchor boxes.
## **4. Why were anchor boxes invented?**

Let's understand the problem they solve.

Imagine an image containing three objects:

[Object Detection | CloudFactory Computer Vision Wiki](https://images.openai.com/static-rsc-4/f007cHOZtsR8cRzIHxlLSJMDAy9XU2fKGV8XPiLYBpsW6NqNbATA2Zdn8K3A0vrMfOgUOH4nLxBBk-matglBcyilHX5Q01-ZnBBl9yg-5DDnCE_rhv3H4Q5kLrIaRy-xsk5Gl95aIW4a_1wmRl0h6psIR7fVzwuEnPsyIWDe4Bs?purpose=inline)

[wiki.cloudfactory.com](http://wiki.cloudfactory.com)

Consider their shapes:

- Car: relatively wide.
- Person: relatively tall.
- Bus: much wider and larger.

If we ask a neural network to predict bounding boxes directly, it needs to learn the position, width and height of objects from scratch.

This makes the prediction problem more challenging.

Researchers introduced anchor boxes to provide predefined geometric references.

For example, at a particular image location, we could provide:

Wide

Suitable starting shape for cars or buses.

Tall

Suitable starting shape for pedestrians.

Square

Suitable starting shape for square-like objects.

The network can then learn how to adjust these initial rectangles.

**Important:** Anchor boxes are not the final detected objects. They are starting references that the model can classify and refine.
# **5. Understanding the two important properties**

Every anchor box has two important properties:
### **A. Scale**

Scale determines how large or small the anchor box should be.

For example, consider three square anchors:

Small

Medium

Large

A small scale can help represent smaller objects, while a large scale can help represent larger objects.

In your problem, scales are provided as a list:

```
scales = [32, 64, 128]
```
### **B. Aspect ratio**

Aspect ratio determines the shape of the anchor box.

It describes the relationship between width and height.

\[ r = \frac{width}{height} \]

For example:

Aspect ratio

Shape

0.5

Tall rectangle

1.0

Square

2.0

Wide rectangle

Let's understand this visually:

**0.5**

Width / height

**1.0**

Square

**2.0**

Wide rectangle

So, by combining different scales and aspect ratios, we can generate anchors for objects of different sizes and shapes.
# **6. Why do we need a feature grid?**

This is probably the most important concept to understand before implementing the algorithm.

Imagine an image of size 8 × 8 pixels.

Instead of generating anchor boxes at every individual pixel, the detector uses a feature map (also called a feature grid) to determine the locations where anchors should be generated.

For example, suppose:

```
image_size = 8
feature_size = 2
```

Our feature grid looks like this:
## **2 × 2 feature grid**
# **0**

Grid cell
# **1**

Grid cell
# **2**

Grid cell
# **3**

Grid cell

Four grid cells, each responsible for generating anchors around its center.

We have four grid cells.

Each grid cell will have a center point, and we generate anchors around that point.

But our original image is 8 × 8, while our feature grid is only 2 × 2.

How do we convert feature-grid positions into image coordinates?

That's the job of **stride**.
# **7. Understanding stride**

Stride tells us how far apart two neighboring grid cells are in the original image's coordinate system.

The formula is:

\[ stride = \frac{image\_size}{feature\_size} \]

Using our example:

\[ stride = \frac{8}{2}=4 \]

This means each grid cell corresponds to a spacing of 4 pixels in the original image.

Let's see the positions:
## **Image coordinate system (8 × 8)**

Green dots represent the centers of the four feature-grid cells. The distance between neighboring centers is 4 pixels.

Now we know where the grid cells are located in image coordinates.
# **8. Finding the center of each grid cell**

Here is where the 0.5 in the problem becomes important.

The formula is:

\[ c_x = (j+0.5)\times stride \]

\[ c_y = (i+0.5)\times stride \]

Where:

- `i` = row index.
- `j` = column index.
- `stride` = distance between grid cells.

Why do we add 0.5?

Because we want the **center of the cell**, not its top-left corner.

Consider the first cell.

Its boundaries are:

- Left = 0
- Right = 4
- Top = 0
- Bottom = 4

Its center is:

\[ c_x=(0+0.5)\times4=2 \]

\[ c_y=(0+0.5)\times4=2 \]

Therefore:

\[ Center=(2,2) \]

Let's calculate all four centers.

Row (i)

Column (j)

Center (cx, cy)

0

0

(2, 2)

0

1

(6, 2)

1

0

(2, 6)

1

1

(6, 6)

Notice the order:

1. First row, first column.
2. First row, second column.
3. Second row, first column.
4. Second row, second column.

This is called **row-major order**.
# **9. Calculating anchor width and height**

Now we know the center of each grid cell.

But we still need to decide how big each anchor should be.

The problem gives us two inputs:

```
scales = [2]
aspect_ratios = [1.0]
```

The formulas are:

\[ w=s\times\sqrt{r} \]

\[ h=\frac{s}{\sqrt{r}} \]

Where:

- `s` = scale.
- `r` = aspect ratio.
- `w` = width.
- `h` = height.

Why square root?

Remember:

\[ r=\frac{w}{h} \]

We want the scale to represent the geometric mean of width and height:

\[ s=\sqrt{w\times h} \]

Combining these two relationships gives:

\[ w=s\sqrt r \]

\[ h=\frac{s}{\sqrt r} \]

Let's calculate an example.

Given:

```
scale = 4
aspect_ratio = 1.0
```

Width:

\[ w=4\times\sqrt{1}=4 \]

Height:

\[ h=\frac{4}{\sqrt{1}}=4 \]

So our anchor is 4 × 4.

Now change the aspect ratio to 2.

\[ w=4\times\sqrt{2}=5.657 \]

\[ h=\frac{4}{\sqrt{2}}=2.828 \]

Now the anchor becomes wider and shorter.

**Important observation:** Changing the aspect ratio changes the shape, but the area stays the same for a fixed scale.

\[ w\times h=s^2 \]
# **10. Converting center, width and height into bounding box coordinates**

Our anchor currently has:

- Center: \((c_x,c_y)\)
- Width: \(w\)
- Height: \(h\)

But the required output is:

```
[x1, y1, x2, y2]
```

We calculate:

\[ x_1=c_x-\frac{w}{2} \]

\[ y_1=c_y-\frac{h}{2} \]

\[ x_2=c_x+\frac{w}{2} \]

\[ y_2=c_y+\frac{h}{2} \]

Why?

Because the center is exactly halfway between the left and right boundaries, and halfway between the top and bottom boundaries.

Let's use:

```
cx = 4
cy = 4
w = 4
h = 4
```

Then:

\[ x_1=4-2=2 \]

\[ y_1=4-2=2 \]

\[ x_2=4+2=6 \]

\[ y_2=4+2=6 \]

Our final anchor box is:

```
[2.0, 2.0, 6.0, 6.0]
```

And that's exactly the coordinate format the problem expects.
# **11. Putting everything together: complete dry run**

Let's solve the second example from your question.

```
feature_size = 2
image_size = 8

scales = [2]
aspect_ratios = [1.0]
```

**Step 1: Calculate stride**

\[ stride=\frac{8}{2}=4 \]

**Step 2: Calculate width and height**

\[ w=2\times\sqrt{1}=2 \]

\[ h=\frac{2}{\sqrt{1}}=2 \]

**Step 3: Generate grid centers**

Cell

Center

(0, 0)

(2, 2)

(0, 1)

(6, 2)

(1, 0)

(2, 6)

(1, 1)

(6, 6)

**Step 4: Generate bounding boxes**

For center (2, 2):

```
[2-1, 2-1, 2+1, 2+1]
# [1, 1, 3, 3]
```

For center (6, 2):

```
[6-1, 2-1, 6+1, 2+1]
# [5, 1, 7, 3]
```

For center (2, 6):

```
[2-1, 6-1, 2+1, 6+1]
# [1, 5, 3, 7]
```

For center (6, 6):

```
[6-1, 6-1, 6+1, 6+1]
# [5, 5, 7, 7]
```

Final result:

```
[
    [1.0, 1.0, 3.0, 3.0],
    [5.0, 1.0, 7.0, 3.0],
    [1.0, 5.0, 3.0, 7.0],
    [5.0, 5.0, 7.0, 7.0]
]
```

Matches the expected output!
# **12. Understanding the iteration order**

This is particularly important for passing the coding problem.

Suppose:

```
feature_size = 2
scales = [2, 4]
aspect_ratios = [0.5, 1.0]
```

At every grid cell, we generate:

\[ 2\ scales \times 2\ ratios = 4\ anchors \]

Our grid has:

\[ 2\times2=4\ cells \]

Therefore:

\[ Total\ Anchors=4\times4=16 \]

The required iteration order is:

1. Iterate through rows (`i`).
2. Iterate through columns (`j`).
3. Iterate through scales (`s`).
4. Iterate through aspect ratios (`r`).

Think of it as four nested loops:

```
for i in range(feature_size):
    for j in range(feature_size):
        for s in scales:
            for r in aspect_ratios:
                # Generate anchor
```

Why this order?

Because the question explicitly requires row-major grid order, then scale, then aspect ratio.

Changing the order will produce the correct boxes but potentially in the wrong sequence, causing test failures.
# **13. Now let's implement the Python solution**

Here is the complete implementation.

```

import math

def generate_anchors(feature_size, image_size, scales, aspect_ratios):

    stride = image_size / feature_size

    anchors = []

    for i in range(feature_size):

        for j in range(feature_size):

            # Calculate center of the grid cell
            cx = (j + 0.5) * stride
            cy = (i + 0.5) * stride

            for s in scales:

                for r in aspect_ratios:

                    # Calculate width and height
                    w = s * math.sqrt(r)
                    h = s / math.sqrt(r)

                    # Convert center, width and height
                    # into bounding box coordinates
                    x1 = cx - w / 2
                    y1 = cy - h / 2
                    x2 = cx + w / 2
                    y2 = cy + h / 2

                    anchors.append([
                        float(x1),
                        float(y1),
                        float(x2),
                        float(y2)
                    ])

    return anchors

```
## **14. Understanding each part of the code**

Code

Purpose

`stride = image_size / feature_size`

Finds spacing between grid cells

`anchors = []`

Stores all generated boxes

`for i`

Iterates through grid rows

`for j`

Iterates through grid columns

`cx`

Calculates horizontal center

`cy`

Calculates vertical center

`for s`

Iterates through scales

`for r`

Iterates through aspect ratios

`math.sqrt(r)`

Calculates square root of aspect ratio

`anchors.append()`

Stores the generated bounding box
## **15. Try understanding it with this interactive example**

Change the inputs and observe how the number of anchors changes.

**Anchor count calculator**

Feature grid size

**2 × 2**

Number of scales

**2**

Number of aspect ratios

**2**

Grid cells
# **4**

Anchors per cell
# **4**

Total anchors generated
# **16**

\[ 2^2 \times 2 \times 2 = 16 \]
# **16. Complexity analysis**

Let:

- \(F\) = feature grid size.
- \(S\) = number of scales.
- \(R\) = number of aspect ratios.

We have four nested loops.

**Time complexity:**

\[ O(F^2\times S\times R) \]

Because we visit every grid cell and generate an anchor for every scale-ratio combination.

**Space complexity:**

\[ O(F^2\times S\times R) \]

Because we store every generated anchor in the output list.
# **17. What happens after anchor generation in a real object detector?**

This is useful interview knowledge because generating anchors is only the beginning.

In models such as Faster R-CNN and SSD, the model uses anchors as references.

The general process is:

**Input image**

**CNN feature extraction**

Extract useful image features

**Generate anchor boxes**

Different sizes and shapes at grid locations

**Classification**

Is there an object? What class?

**Box regression**

How should we adjust the box?

**Final detected bounding boxes**

Usually followed by confidence filtering and NMS

One important distinction: Faster R-CNN uses a Region Proposal Network to score and refine anchors before subsequent detection stages. SSD predicts class scores and box adjustments using its detection heads.
# **18. Interview questions to test your understanding**

Before moving to the next topic, try answering these without looking at the explanations.

**Knowledge check**

0/5 answered

**1. What is an anchor box?**

The final bounding box around an object

A predefined box used as an initial reference for object detection

A pixel in an image

A feature extracted by CNN

**2. Why do we use the 0.5 offset when calculating the center?**

To shift the box randomly

To calculate the bottom-right corner

To locate the center of each grid cell

To increase the stride

**3. If feature_size = 4 and image_size = 32, what is the stride?**

4

8

16

128

**4. If scale = 4 and aspect ratio = 2, what is the width?**

4

2

4 × √2

4 / √2

**5. If feature_size = 3, scales has 2 values and aspect_ratios has 3 values, how many anchors are generated?**

9

18

36

54

Check my answers

**My recommendation:** Make sure you understand the relationship between feature grid, stride, center coordinates, scale and aspect ratio before memorizing the code. Once those five concepts are clear, this problem becomes a straightforward nested-loop implementation.