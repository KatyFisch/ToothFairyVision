import matplotlib.pyplot as plt
import matplotlib.patches as patches

def plot_objects(class_names, images=None, labels=None, predictions=None, NUM_IMAGES=1, CONF_THRESHOLD=0.5):

    fig, axes = plt.subplots(
        NUM_IMAGES, 1,
        figsize=(12, NUM_IMAGES * 6)
    )

    if NUM_IMAGES == 1:
        axes = [axes]



    for n, ax in enumerate(axes):

        # Convert image to HWC
        img = images[n].permute(1, 2, 0).numpy()

        # Display image
        ax.imshow(img.squeeze(), cmap="gray" if img.shape[-1] == 1 else None)

        # Ground-truth boxes (green)
        if labels is not None:
            for box, label in zip(labels[n]["boxes"], labels[n]["labels"]):

                # YOLO normalized xywh -> pixel xyxy
                h, w = img.shape[:2]

                cx, cy, bw, bh = box.tolist()

                x_min = (cx - bw / 2) * w
                y_min = (cy - bh / 2) * h
                box_w = bw * w
                box_h = bh * h

                rect = patches.Rectangle(
                    (x_min, y_min), box_w, box_h,
                    linewidth=1.5,
                    edgecolor="lime",
                    facecolor="none"
                )
                ax.add_patch(rect)
                ax.text(
                    x_min, y_min + box_h,
                    f"{class_names.get(label.item(), label.item())}",
                    color="black",
                    fontsize=6,
                    bbox={"facecolor": "lime", "alpha": 0.7, 'mutation_aspect':0.1}
                )

        # Predicted boxes (red)
        if predictions is not None:
            for box, label, score in zip(
                predictions[n]["boxes"], predictions[n]["labels"], predictions[n]["scores"]
            ):

                if score < CONF_THRESHOLD:
                    continue

                x_min, y_min, x_max, y_max = box.tolist()

                rect = patches.Rectangle(
                    (x_min, y_min),
                    x_max - x_min,
                    y_max - y_min,
                    linewidth=1.5,
                    edgecolor="red",
                    facecolor="none"
                )
                ax.add_patch(rect)

                ax.text(
                    x_min, y_min,
                    f"{class_names.get(label.item(), label.item())}: {score:.2f}",
                    color="black",
                    fontsize=6,
                    bbox={"facecolor": "red", "alpha": 0.7, 'mutation_aspect':0.1}
                )

        ax.axis("off")

        ax.set_title("Ground truth: green | Predictions: red")
    