from django.urls import path

from . import views

app_name = "tracker"

urlpatterns = [
    path("", views.site_list, name="site_list"),
    path("sites/<slug:slug>/", views.site_detail, name="site_detail"),
    path("sites/<slug:slug>/upload/", views.upload, name="upload"),
    path("reports/<int:pk>/", views.report_detail, name="report_detail"),
]
